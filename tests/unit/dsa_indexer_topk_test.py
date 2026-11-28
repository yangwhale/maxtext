# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests of the DSA indexer top-k (layers/dsa_sparse.chunked_topk, kernels/dsa/sc_topk.py).

The native exact top-k rule: every visible key above the k-th score, then the keys tied with it in position order;
indices ascending, invalid entries (fewer than k visible keys) at the tail. CPU tests run the score kernel in Pallas
interpret mode and the ordered select through its plain-JAX contract (dsa_topk_impl='tokamax_xla'), and check every
switch combination (dsa_topk_ordered, dsa_indexer_pipeline, dsa_topk_row_lengths, dsa_topk_check) bit-identical to
the previous select and to a numpy native rule, under heavy ties (ReLU zero scores, integer scores), packed
documents, padding, CP ranks, short rows and the first token. The TPU test checks the SparseCore kernel itself.
"""

import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.kernels.dsa import sc_topk
from maxtext.layers import dsa_sparse


def _native(scores, k):
  """numpy native rule on masked scores (masked: <= NEG / 2 or -inf) -> (idx ascending, 0 tail), valid."""
  t, _ = scores.shape
  idx = np.zeros((t, k), np.int32)
  val = np.zeros((t, k), bool)
  for r, row in enumerate(scores):
    vis = row > dsa_sparse.NEG * 0.5
    if vis.sum() <= k:
      sel = np.nonzero(vis)[0]
    else:
      cut = np.sort(row[vis])[::-1][k - 1]
      gt = np.nonzero(vis & (row > cut))[0]
      eq = np.nonzero(vis & (row == cut))[0][: k - len(gt)]
      sel = np.sort(np.concatenate([gt, eq]))
    idx[r, : len(sel)] = sel
    val[r, : len(sel)] = True
  return idx, val


class _Cfg:
  indexer_use_approx_top_k = False
  dsa_topk_impl = "lax"
  dsa_topk_ordered = False
  dsa_topk_check = False
  dsa_topk_row_lengths = False
  dsa_indexer_pipeline = False
  dsa_indexer_pipeline_group = True
  dsa_indexer_fp32_scores = False


def _case(rng, kind, s, hi=4, d=128):
  """Indexer q / k / w for one score pattern (kind) over s keys."""
  if kind == "relu0":  # most q . k < 0: most visible keys score exactly 0, the k-th value is a big tie at 0
    k = np.abs(rng.standard_normal((s, d)))
    q = -np.abs(rng.standard_normal((s, hi, d)))
    pos = rng.random((s, hi)) < 0.02
    q[pos] = -q[pos]
    w = np.abs(rng.standard_normal((s, hi)))
  else:  # small integers: exact score ties everywhere
    k = rng.integers(-2, 3, (s, d)).astype(np.float64)
    q = rng.integers(-1, 2, (s, hi, d)).astype(np.float64)
    w = rng.integers(1, 3, (s, hi)) * np.where(rng.random((s, hi)) < 0.2, -1.0, 1.0)
  seg = np.zeros(s, np.int32)
  cuts = np.sort(rng.choice(np.arange(1, s - 1), 3, replace=False))
  for i, (a, b) in enumerate(zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [s]]))):
    seg[a:b] = i + 1
  seg[s - s // 16 :] = 0  # padding tail
  return (jnp.asarray(q, jnp.bfloat16), jnp.asarray(w, jnp.float32), jnp.asarray(k, jnp.bfloat16), jnp.asarray(seg))


def _run(cfg, qc, wc, k, qpos, qseg, kseg, topk, q_chunk, tq, tk):
  out = jax.jit(
      lambda *a: dsa_sparse.chunked_topk(*a, topk=topk, q_chunk=q_chunk, impl="pallas_interpret", tq=tq, tk=tk, cfg=cfg)
  )(qc, wc, k, qpos, qseg, kseg)
  return tuple(np.asarray(x) for x in out)


@pytest.mark.cpu_only
class DsaIndexerTopkCpuTest(unittest.TestCase):

  def test_switches_match_previous_select_and_native_rule(self):
    rng = np.random.default_rng(0)
    # (local tokens, cp, topk, q chunk, tq, tk): 3 chunks (pipeline pairs, no tail), S / k = 2 (short-sequence
    # branch), S and tk multiples of 1024 (linear score layout)
    for (t, cp, topk, q_chunk, tq, tk), kind in itertools.product(
        [(192, 2, 64, 64, 64, 128), (128, 2, 128, 64, 64, 128), (512, 2, 128, 256, 128, 1024)], ("relu0", "int")
    ):
      s = t * cp
      q, w, k, seg = _case(rng, kind, s)
      for rank in range(cp):
        qpos = dsa_sparse.local_token_index(t, cp, rank, True)
        qc, wc, qseg = q[qpos], w[qpos], seg[qpos]
        base = _run(_Cfg, qc, wc, k, qpos, qseg, seg, topk, q_chunk, tq, tk)
        sc = np.asarray(dsa_sparse.indexer_scores_pallas(qc, wc, k, qpos, qseg, seg, tq=tq, tk=tk, interpret=True))
        n_idx, n_val = _native(sc, topk)
        np.testing.assert_array_equal(np.where(base[1], base[0], -1), np.where(n_val, n_idx, -1))
        expected = np.minimum((sc > dsa_sparse.NEG * 0.5).sum(1), topk).sum()
        for pipe, rl, check in itertools.product((False, True), (False, True), (False, True)):
          cfg = type(
              "C",
              (_Cfg,),
              {
                  "dsa_topk_impl": "tokamax_xla",
                  "dsa_topk_ordered": True,
                  "dsa_indexer_pipeline": pipe,
                  "dsa_topk_row_lengths": rl,
                  "dsa_topk_check": check,
              },
          )
          got = _run(cfg, qc, wc, k, qpos, qseg, seg, topk, q_chunk, tq, tk)
          with self.subTest(t=t, kind=kind, rank=rank, pipe=pipe, rl=rl, check=check):
            np.testing.assert_array_equal(got[0], base[0])
            np.testing.assert_array_equal(got[1], base[1])
            self.assertEqual(got[2][0], expected)  # selected
            self.assertEqual(got[2][1], expected)  # expected (visible counts from the score kernel)
            self.assertEqual(got[2][4], 0)  # check mismatches

  def test_score_kernel_options(self):
    rng = np.random.default_rng(1)
    s, t = 1024, 256
    q, w, k, seg = _case(rng, "relu0", s)
    qpos = jnp.arange(s - t, s, dtype=jnp.int32)
    qc, wc, qseg = q[qpos], w[qpos], seg[qpos]
    kw = {"tq": 128, "tk": 256, "interpret": True}
    ref = np.asarray(dsa_sparse.indexer_scores_pallas(qc, wc, k, qpos, qseg, seg, **kw))
    inf, cnt = dsa_sparse.indexer_scores_pallas(
        qc, wc, k, qpos, qseg, seg, mask_value=-jnp.inf, count_visible=True, clamp_keys=True, **kw
    )
    skip, _ = dsa_sparse.indexer_scores_pallas(
        qc, wc, k, qpos, qseg, seg, mask_value=-jnp.inf, count_visible=True, skip_past=True, **kw
    )
    lin, _ = dsa_sparse.indexer_scores_pallas(
        qc,
        wc,
        k,
        qpos,
        qseg,
        seg,
        mask_value=-jnp.inf,
        count_visible=True,
        tq=128,
        tk=1024,
        interpret=True,
        linear_out=True,
    )
    inf = np.asarray(inf)
    np.testing.assert_array_equal(np.where(ref > dsa_sparse.NEG * 0.5, ref, -np.inf), inf)
    np.testing.assert_array_equal(np.asarray(cnt), (ref > dsa_sparse.NEG * 0.5).sum(1))
    cols = np.arange(s)[None, :] <= np.asarray(qpos)[:, None]
    np.testing.assert_array_equal(np.where(cols, np.asarray(skip), 0), np.where(cols, inf, 0))
    np.testing.assert_array_equal(np.asarray(lin).reshape(t, s), inf)
    self.assertFalse(np.any((inf == 0) & np.signbit(inf)))  # zero scores are +0.0 (the SparseCore ranks bits)
    bits, _ = dsa_sparse.indexer_scores_pallas(
        qc,
        wc,
        k,
        qpos,
        qseg,
        seg,
        mask_value=-jnp.inf,
        count_visible=True,
        tq=128,
        tk=1024,
        interpret=True,
        linear_out=True,
        bits_out=True,
    )
    self.assertEqual(bits.dtype, jnp.int32)
    np.testing.assert_array_equal(np.asarray(bits).reshape(t, s), inf.view(np.int32))

  def test_fp32_scores(self):
    rng = np.random.default_rng(2)
    s = 512
    q = rng.standard_normal((s, 4, 128)).astype(np.float32)
    w = rng.standard_normal((s, 4)).astype(np.float32)
    k = rng.standard_normal((s, 128)).astype(np.float32)
    seg = jnp.ones((s,), jnp.int32)
    pos = jnp.arange(s, dtype=jnp.int32)
    got = np.asarray(
        dsa_sparse.indexer_scores_pallas(
            jnp.asarray(q), jnp.asarray(w), jnp.asarray(k), pos, seg, seg, tq=128, tk=256, interpret=True, fp32=True
        )
    )
    ref = np.einsum(
        "tsh,th->ts",
        np.maximum(np.einsum("thd,sd->tsh", q.astype(np.float64), k.astype(np.float64)), 0),
        w.astype(np.float64),
    )
    vis = np.arange(s)[None, :] <= np.arange(s)[:, None]
    self.assertLess(np.max(np.abs(np.where(vis, got - ref, 0))) / np.max(np.abs(ref)), 1e-6)

  def test_ordered_contract_reference(self):
    rng = np.random.default_rng(3)
    for trial in range(10):
      b, n = 16, 512
      k = int(rng.choice([16, 64, 256, 512]))
      x = (np.round(rng.standard_normal((b, n)) * (1 if trial % 2 else 4)) / 2).astype(np.float32)
      x[rng.random((b, n)) < 0.3] = -np.inf
      x[0], x[1] = 0.0, -np.inf  # all tied; nothing selectable
      rl = rng.integers(0, n + 1, b).astype(np.int32)
      got = np.asarray(sc_topk.topk_ordered_reference(jnp.asarray(x), k, jnp.asarray(rl)))
      xm = np.where(np.arange(n)[None] < rl[:, None], x, -np.inf)
      n_idx, n_val = _native(np.where(np.isinf(xm), dsa_sparse.NEG, xm), k)
      np.testing.assert_array_equal(got, np.where(n_val, n_idx, -1))


@pytest.mark.tpu_only
class DsaIndexerTopkTpuTest(unittest.TestCase):

  def test_sparsecore_select_matches_contract(self):
    if jax.default_backend() != "tpu":
      self.skipTest("needs a TPU with SparseCore")
    rng = np.random.default_rng(0)
    for b, n, k in ((256, 262144, 2048), (256, 32768, 2048)):
      for kind in ("normal", "relu0", "int"):
        x = rng.standard_normal((b, n)).astype(np.float32)
        if kind == "relu0":
          x = np.where(rng.random((b, n)) < 0.995, 0.0, np.abs(x)).astype(np.float32)
        elif kind == "int":
          x = (np.round(x * 2) + 0.0).astype(np.float32)  # + 0.0: no -0.0 (ranked by bits)
        pos = np.sort(rng.integers(0, n, b)).astype(np.int32)
        pos[0], pos[1] = 0, k // 3  # the first token; fewer than k visible keys
        x = np.where(np.arange(n)[None, :] <= pos[:, None], x, -np.inf).astype(np.float32)
        xs, rl = jnp.asarray(x), jnp.asarray(pos + 1)
        ref = np.asarray(jax.jit(lambda a, l, k=k: sc_topk.topk_ordered_reference(a, k, l))(xs, rl))
        got = np.asarray(jax.jit(lambda a, k=k: sc_topk.sparsecore_topk_ordered(a, k))(xs))
        got_rl = np.asarray(jax.jit(lambda a, l, k=k: sc_topk.sparsecore_topk_ordered(a, k, l))(xs, rl))
        with self.subTest(b=b, n=n, kind=kind):
          np.testing.assert_array_equal(got, ref)
          np.testing.assert_array_equal(got_rl, ref)


if __name__ == "__main__":
  unittest.main()
