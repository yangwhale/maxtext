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

"""Corner cases of DSA sparse attention: the indexer top-k (layers/dsa_sparse.chunked_topk) and the sparse MLA
kernel (kernels/dsa/sparse_mla_sc.make_sparse_mla_v4) against XLA references.

CPU only: the TensorCore kernels run in Pallas interpret mode, the SparseCore gather / scatter-add are replaced by
XLA (as in dsa_sparse_kernel_test.py). Every kernel case checks the outputs (o, lse, max logit) and the gradients
(q, c, k_pe, sink) against the reference and that all of them are finite. Cases: rows that see fewer keys than the
top-k, query blocks and whole chunks without a selected key, every query selecting the same keys, packed documents,
padding tokens, context-parallel ranks (first / middle / last, load-balanced or not), sink = -inf / very negative /
very large, extreme and all-equal bf16 logits, capacity overflow and replay, lengths that are not block multiples,
the MTP layer's zeroed rows, determinism.
"""

import contextlib
import functools
import os
import unittest
from unittest import mock

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.kernels.dsa import bitonic
from maxtext.kernels.dsa import meta as meta_lib
from maxtext.kernels.dsa import sparse_mla_sc as S4
from maxtext.kernels.dsa import sparse_mla_tc as tc
from maxtext.layers import dsa_sparse

H, QB, SEG = 8, 16, 128
# The TPU interpreter with freshly allocated buffers filled with NaN and out-of-bounds reads raising: an output row
# the kernels never fill, or a read past a buffer, shows up as NaN / an error instead of passing by luck.
INTERPRET = pltpu.InterpretParams(uninitialized_memory="nan", out_of_bounds_reads="raise", detect_races=True)


def _scatter_xla(dls, keyss, num_keys, *, seg, ranges=None, init=None, **_):
  """XLA stand-in of the SparseCore scatter-add (dKV[key] += partial rows; keys >= num_keys are dead slots)."""
  del seg, ranges
  out = jnp.zeros((num_keys, 576), jnp.float32) if init is None else init
  for dl, keys in zip(dls, keyss):
    ok = keys < num_keys
    out = out + jax.ops.segment_sum(
        jnp.where(ok[:, None], dl[:, :576], 0.0), jnp.where(ok, keys, 0), num_segments=num_keys
    )
  return out


@contextlib.contextmanager
def _cpu_kernels(**flags):
  """TensorCore kernels in interpret mode, SparseCore gather / scatter-add replaced by XLA, extra module flags."""
  patches = {
      "BITONIC_META": False,
      "DET_SCATTER": False,
      "fwd_staged": functools.partial(S4.fwd_staged, interpret=INTERPRET),
      "bwd_staged": functools.partial(S4.bwd_staged, interpret=INTERPRET),
      "kd_teacher_staged": functools.partial(S4.kd_teacher_staged, interpret=INTERPRET),
      "sc_gather": lambda x, idx, n_valid, **_: jnp.take(x, idx, axis=0),
      "sc_scatter_add_multi": _scatter_xla,
  }
  patches.update(flags)
  with contextlib.ExitStack() as st:
    for name, val in patches.items():
      st.enter_context(mock.patch.object(S4, name, val))
    yield


def _rand(seed, t, s, *, q_scale=0.05):
  """Absorbed query [t, H, 576] bf16, latent [s, 512] / rope key [s, 64] bf16, output cotangent [t, H, 512] bf16."""
  r = np.random.default_rng(seed)

  def f(*shape):
    return r.standard_normal(shape).astype(np.float32)

  q = jnp.asarray(f(t, H, 576) * q_scale, jnp.bfloat16)
  return (
      q,
      jnp.asarray(f(s, 512), jnp.bfloat16),
      jnp.asarray(f(s, 64), jnp.bfloat16),
      jnp.asarray(f(t, H, 512), jnp.bfloat16),
  )


def _select(rows_keys, k):
  """idx [t, k] int32 ascending with the invalid entries (index 0) at the tail, valid [t, k], from per-row key lists."""
  t = len(rows_keys)
  idx = np.zeros((t, k), np.int32)
  valid = np.zeros((t, k), bool)
  for i, keys in enumerate(rows_keys):
    keys = np.sort(np.unique(np.asarray(keys, np.int64)))[:k]
    idx[i, : len(keys)] = keys
    valid[i, : len(keys)] = True
  return jnp.asarray(idx), jnp.asarray(valid)


def _causal_select(t, k, *, seed=0, qpos=None, docs=None):
  """A random causal selection: row i takes min(k, visible) keys among the keys it sees (position <= qpos[i], same
  document), half of them its nearest keys. docs [s] document id of every key (None: one document)."""
  r = np.random.default_rng(seed)
  qpos = np.arange(t) if qpos is None else np.asarray(qpos)
  rows = []
  for i in range(t):
    p = int(qpos[i])
    lo = 0 if docs is None else int(np.searchsorted(docs, docs[p], side="left"))
    vis = np.arange(lo, p + 1)
    n = min(k, len(vis))
    near = vis[-(n // 2) :] if n // 2 else vis[:0]
    rest = np.setdiff1d(vis, near)
    far = r.choice(rest, n - len(near), replace=False) if n > len(near) else rest[:0]
    rows.append(np.concatenate([near, far]))
  return _select(rows, k)


def _metas(idx, valid, s, *, nch=2, cap=None):
  """Per-chunk tables; default capacity: every block's worst case (no overflow)."""
  t, k = idx.shape
  nb_c = t // QB // nch
  if cap is None:
    cap = -(-nb_c * (-(-min(QB * k, s) // SEG) + 1) // 16) * 16
  with mock.patch.object(S4, "BITONIC_META", False):  # the bitonic union kernels are compiled-only (TPU)
    metas, over, need = S4.chunk_metas_fast(idx, valid, s, H, num_chunks=nch, seg=SEG, qb=QB, cap=cap, return_need=True)
  return metas, np.asarray(over), int(need)


def _kernel(q, c, kpe, do, sink, metas, **kw):
  """make_sparse_mla_v4 (return_lse): (o, lse, max logit, lse without the sink) and the gradients of sum(o * do)
  w.r.t. (q, c, k_pe, sink)."""
  with _cpu_kernels():
    fn = S4.make_sparse_mla_v4(H, return_lse=True, **kw)

    def loss(q_, c_, k_, s_):
      o, lse, mx, lns = fn(q_, c_, k_, s_, metas)
      return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse, mx, lns)

    (_, outs), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q, c, kpe, sink)
    return jax.block_until_ready((outs, grads))


def _reference(q, c, kpe, do, sink, idx, valid):
  """dsa_sparse.sparse_attention_ref: (o, lse, max logit) and the gradients of sum(o * do)."""

  def loss(q_, c_, k_, s_):
    o, lse, mx = dsa_sparse.sparse_attention_ref(q_, c_, k_, s_, idx, valid)
    return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse, mx)

  (_, outs), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q, c, kpe, sink)
  return outs, grads


def _f32(a):
  return np.asarray(jnp.asarray(a, jnp.float32))


def _bytes(tree):
  return [_f32(a).tobytes() for a in jax.tree.leaves(tree)]


class _Base(unittest.TestCase):
  """Shared assertions."""

  def assert_finite(self, tree, what=""):
    for i, a in enumerate(jax.tree.leaves(tree)):
      a = _f32(a)
      self.assertTrue(np.isfinite(a).all(), f"{what} leaf {i} {a.shape}: {int((~np.isfinite(a)).sum())} non-finite")

  def assert_rel(self, a, b, tol, what):
    a, b = _f32(a), _f32(b)
    err = float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-30)) if a.size else 0.0
    self.assertLess(err, tol, f"{what}: max |a - b| / max |b| = {err:.3g}")

  def check_against_reference(
      self,
      q,
      c,
      kpe,
      do,
      sink,
      idx,
      valid,
      *,
      nch=2,
      cap=None,
      o_tol=2e-2,
      g_tol=2e-2,
      lse_atol=1e-3,
      lse_rtol=1e-6,
      kernel_kw=None,
  ):
    """Kernel vs reference: o, lse (with the sink), max logit (without it), the four gradients; all finite."""
    metas, over, _ = _metas(idx, valid, c.shape[0], nch=nch, cap=cap)
    self.assertFalse(over.any(), "test setup: capacity overflow")
    (o, lse, mx, _), grads = _kernel(q, c, kpe, do, sink, metas, **(kernel_kw or {}))
    (o_r, lse_r, mx_r), grads_r = _reference(q, c, kpe, do, sink, idx, valid)
    self.assert_finite((o, lse, grads), "kernel")
    self.assert_finite((o_r, lse_r, grads_r), "reference")
    self.assert_rel(o, o_r, o_tol, "o")
    np.testing.assert_allclose(_f32(lse), _f32(lse_r), atol=lse_atol, rtol=lse_rtol, err_msg="lse")
    # max logit: -inf exactly for rows without keys, else close
    np.testing.assert_array_equal(np.isfinite(_f32(mx)), np.isfinite(_f32(mx_r)))
    fin = np.isfinite(_f32(mx_r))
    np.testing.assert_allclose(_f32(mx)[fin], _f32(mx_r)[fin], atol=lse_atol, rtol=lse_rtol, err_msg="max logit")
    for name, a, b in zip(("dq", "dc", "dk_pe", "dsink"), grads, grads_r):
      self.assert_rel(a, b, g_tol, name)
    return (o, lse, mx), grads


@pytest.mark.cpu_only
class DsaKernelCornerCaseTest(_Base):
  """The sparse MLA kernel on corner-case selections (interpret mode)."""

  def test_rows_with_fewer_visible_keys_than_topk(self):
    t, k = 256, 64  # rows 0..62 see fewer than 64 keys; rows 100 / 101 select a single key
    idx, valid = _causal_select(t, k)
    idx, valid = np.array(idx), np.array(valid)
    for row in (100, 101):
      idx[row], valid[row] = 0, False
      idx[row, 0], valid[row, 0] = row, True
    q, c, kpe, do = _rand(1, t, t)
    sink = jnp.asarray(np.random.default_rng(2).standard_normal(H), jnp.float32)
    self.check_against_reference(q, c, kpe, do, sink, jnp.asarray(idx), jnp.asarray(valid))

  def test_query_blocks_and_a_whole_chunk_without_keys(self):
    t, k = 256, 32
    idx, valid = _causal_select(t, k)
    empty = np.zeros(t, bool)
    empty[:128] = True  # the whole first chunk (nch = 2)
    empty[160:192] = True  # two query blocks of the second chunk
    empty[200] = True  # one row inside a block
    valid = jnp.where(jnp.asarray(empty)[:, None], False, valid)
    q, c, kpe, do = _rand(3, t, t)
    for sink in (jnp.linspace(-2.0, 2.0, H, dtype=jnp.float32), jnp.full((H,), -jnp.inf, jnp.float32)):
      with self.subTest(sink=np.asarray(sink)[:2].tolist()):
        (o, lse, mx), (dq, _, _, _) = self.check_against_reference(q, c, kpe, do, sink, idx, valid)
        np.testing.assert_array_equal(_f32(o)[empty], 0.0)
        np.testing.assert_array_equal(_f32(dq)[empty], 0.0)
        np.testing.assert_array_equal(_f32(mx)[empty], -np.inf)
        want = np.broadcast_to(np.maximum(_f32(sink), tc.M_FLOOR), (int(empty.sum()), H))
        np.testing.assert_array_equal(_f32(lse)[empty], want)  # lse = sink (finite floor without a sink)

  def test_every_query_selects_the_same_keys(self):
    t, k = 256, 48  # one hot set of keys: every block's union is the same k rows, every membership bit set
    idx, valid = _select([np.arange(min(k, i + 1)) for i in range(t)], k)
    q, c, kpe, do = _rand(4, t, t)
    sink = jnp.zeros((H,), jnp.float32)
    self.check_against_reference(q, c, kpe, do, sink, idx, valid)

  def test_sink_extremes(self):
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=5)
    q, c, kpe, do = _rand(5, t, t)
    sinks = {
        "-inf": jnp.full((H,), -jnp.inf, jnp.float32),
        "-1e30": jnp.full((H,), -1e30, jnp.float32),
        "1e4": jnp.full((H,), 1e4, jnp.float32),
        "1e30": jnp.full((H,), 1e30, jnp.float32),
        "mixed": jnp.asarray([-jnp.inf, -1e4, -50.0, 0.0, 3.0, 50.0, 1e4, 1e30], jnp.float32),
    }
    for name, sink in sinks.items():
      with self.subTest(name):
        (o, lse, _), _ = self.check_against_reference(q, c, kpe, do, sink, idx, valid)
        dominated = _f32(sink) >= 1e4  # the sink takes the whole softmax: o = 0 (to bf16 underflow), lse = sink
        np.testing.assert_array_equal(_f32(o)[:, dominated], 0.0)
        np.testing.assert_array_equal(
            _f32(lse)[:, dominated], np.broadcast_to(_f32(sink)[dominated], (t, int(dominated.sum())))
        )

  def test_extreme_and_equal_bf16_logits(self):
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=6)
    sink = jnp.linspace(-1.0, 1.0, H, dtype=jnp.float32)
    with self.subTest("logits ~ 1e4"):
      q, c, kpe, do = _rand(6, t, t, q_scale=400.0)  # |z| up to ~1e4: exp(z - m) must not overflow
      # logits of ~1e4 summed from 576 bf16 products: the f32 rounding of the logits is ~1e-5 relative
      self.check_against_reference(q, c, kpe, do, sink, idx, valid, g_tol=3e-2, lse_rtol=1e-4)
    with self.subTest("all logits equal (q = 0)"):
      q, c, kpe, do = _rand(7, t, t)
      self.check_against_reference(jnp.zeros_like(q), c, kpe, do, sink, idx, valid)
    with self.subTest("all keys equal"):
      q, c, kpe, do = _rand(8, t, t)
      c = jnp.broadcast_to(c[:1], c.shape)
      kpe = jnp.broadcast_to(kpe[:1], kpe.shape)
      self.check_against_reference(q, c, kpe, do, sink, idx, valid)

  def test_packed_documents_and_padding(self):
    t, k = 256, 32
    # documents [0, 70), [70, 71) (a one-token document), [71, 200), padding (segment 0) from 216
    seg = np.ones(t, np.int32)
    seg[70] = 2
    seg[71:200] = 3
    seg[200:216] = 4
    seg[216:] = 0
    q, c, kpe, do = _rand(9, t, t)
    qi, ki, wi = _indexer_inputs(10, t, t)
    pos = jnp.arange(t, dtype=jnp.int32)
    idx, valid, _ = dsa_sparse.chunked_topk(
        qi, wi, ki, pos, jnp.asarray(seg), jnp.asarray(seg), topk=k, q_chunk=128, impl="xla", tq=128, tk=128
    )
    _assert_selection_visible(self, idx, valid, np.arange(t), seg, seg)
    sink = jnp.zeros((H,), jnp.float32)
    (o, _, _), grads = self.check_against_reference(q, c, kpe, do, sink, idx, valid)

    # padding content must not reach the real tokens: change every padding row / key and compare the real rows
    pad = seg == 0
    r = np.random.default_rng(11)

    def bump(a, n):
      return jnp.where(
          jnp.asarray(pad).reshape((-1,) + (1,) * (a.ndim - 1)), jnp.asarray(r.standard_normal(a.shape) * n, a.dtype), a
      )

    q2, c2, kpe2, qi2, ki2 = bump(q, 3.0), bump(c, 3.0), bump(kpe, 3.0), bump(qi, 3.0), bump(ki, 3.0)
    idx2, valid2, _ = dsa_sparse.chunked_topk(
        qi2, wi, ki2, pos, jnp.asarray(seg), jnp.asarray(seg), topk=k, q_chunk=128, impl="xla", tq=128, tk=128
    )
    np.testing.assert_array_equal(np.asarray(idx2)[~pad], np.asarray(idx)[~pad])
    np.testing.assert_array_equal(np.asarray(valid2)[~pad], np.asarray(valid)[~pad])
    metas2, _, _ = _metas(idx2, valid2, t)
    (o2, _, _, _), grads2 = _kernel(q2, c2, kpe2, do, sink, metas2)
    self.assert_finite((o2, grads2), "padding changed")
    np.testing.assert_allclose(_f32(o2)[~pad], _f32(o)[~pad], rtol=0, atol=0)
    np.testing.assert_allclose(_f32(grads2[0])[~pad], _f32(grads[0])[~pad], rtol=0, atol=0)
    for g2, g1 in zip(grads2[1:3], grads[1:3]):  # dc, dk_pe of the real keys
      np.testing.assert_allclose(_f32(g2)[~pad], _f32(g1)[~pad], rtol=1e-6, atol=1e-6)

  def test_context_parallel_ranks(self):
    cp, t_glob, k = 4, 256, 32
    t = t_glob // cp
    q_g, c, kpe, do_g = _rand(12, t_glob, t_glob)
    sink = jnp.linspace(-1.0, 1.0, H, dtype=jnp.float32)
    for lb in (False, True):
      for rank in (0, 1, cp - 1):
        with self.subTest(load_balanced=lb, rank=rank):
          qpos = np.asarray(dsa_sparse.local_token_index(t, cp, rank, lb))
          idx, valid = _causal_select(t, k, seed=13 + rank, qpos=qpos)
          _assert_selection_visible(self, idx, valid, qpos, None, None)
          self.check_against_reference(q_g[qpos], c, kpe, do_g[qpos], sink, idx, valid)

  def test_keys_not_a_multiple_of_the_block(self):
    t, s, k = 128, 250, 32  # 250 keys: not a multiple of 8 / 128; rank-1-like query offset so keys past t are used
    qpos = np.arange(t) + (s - t)
    idx, valid = _causal_select(t, k, seed=14, qpos=qpos)
    q, c, kpe, do = _rand(14, t, s)
    self.check_against_reference(q, c, kpe, do, jnp.zeros((H,), jnp.float32), idx, valid)

  def test_lengths_not_a_multiple_of_the_block_raise(self):
    idx, valid = _causal_select(250, 16)
    with self.assertRaisesRegex(ValueError, "whole 16-query blocks"):
      _metas(idx, valid, 250)
    idx, valid = _causal_select(256, 16)
    metas, _, _ = _metas(idx, valid, 256)
    q, c, kpe, do = _rand(15, 240, 256)  # 240 queries for tables of 256
    with self.assertRaisesRegex(ValueError, "whole 16-query blocks|blocks of 16 queries"):
      _kernel(q, c, kpe, do, jnp.zeros((H,), jnp.float32), metas)
    q, c, kpe, do = _rand(15, 256, 256)
    with self.assertRaisesRegex(ValueError, "sink must be"):
      _kernel(q, c, kpe, do, jnp.zeros((H + 1,), jnp.float32), metas)
    with self.assertRaisesRegex(ValueError, "built for 256 keys"):
      _kernel(q, c[:240], kpe[:240], do, jnp.zeros((H,), jnp.float32), metas)
    with self.assertRaisesRegex(ValueError, "local length must be even"):
      dsa_sparse.local_token_index(63, 4, 1, True)

  def test_capacity_overflow_and_replay(self):
    t, k = 256, 96
    idx, valid = _causal_select(t, k, seed=16)
    q, c, kpe, do = _rand(16, t, t)
    sink = jnp.zeros((H,), jnp.float32)
    _, over, need = _metas(idx, valid, t, nch=1, cap=16)
    self.assertTrue(over.any())  # the minimum capacity (one segment per block) is too small
    self.assertEqual(S4.pick_capacity(need, [16, need - 1, need, need + 16]), need)
    self.assertIsNone(S4.pick_capacity(need, [16, need - 1]))
    # the replay program (a capacity that fits) gives the outputs of any larger capacity, bit for bit
    m_fit, over_fit, _ = _metas(idx, valid, t, nch=1, cap=need)
    m_big, _, _ = _metas(idx, valid, t, nch=1, cap=need + 32)
    self.assertFalse(over_fit.any())
    fit = _kernel(q, c, kpe, do, sink, m_fit)
    self.assertEqual(_bytes(fit), _bytes(_kernel(q, c, kpe, do, sink, m_big)))
    self.check_against_reference(q, c, kpe, do, sink, idx, valid, nch=1, cap=need)

  def test_mtp_zeroed_rows(self):
    # the MTP layer's input is zero where the shifted token leaves its document (roll_and_mask_by_segment): those
    # rows have all-equal logits (q = 0) and an all-zero indexer query (every score ties at 0)
    t, k = 256, 32
    seg = np.repeat(np.arange(1, 5), 64).astype(np.int32)
    ends = np.r_[seg[1:] != seg[:-1], True]
    q, c, kpe, do = _rand(17, t, t)
    q = jnp.where(jnp.asarray(ends)[:, None, None], 0, q)
    qi, ki, wi = _indexer_inputs(18, t, t)
    qi = jnp.where(jnp.asarray(ends)[:, None, None], 0, qi)
    pos = jnp.arange(t, dtype=jnp.int32)
    idx, valid, cnt = dsa_sparse.chunked_topk(
        qi, wi, ki, pos, jnp.asarray(seg), jnp.asarray(seg), topk=k, q_chunk=128, impl="xla", tq=128, tk=128
    )
    _assert_selection_visible(self, idx, valid, np.arange(t), seg, seg)
    self.assertEqual(float(cnt[0]), float(cnt[1]))  # nothing lost
    # all scores tie: the native rule takes the earliest visible keys
    for row in np.nonzero(ends)[0]:
      lo = int(np.searchsorted(seg, seg[row]))
      n = min(k, row - lo + 1)
      np.testing.assert_array_equal(np.asarray(idx)[row, :n], np.arange(lo, lo + n), err_msg=f"row {row}")
    self.check_against_reference(q, c, kpe, do, jnp.zeros((H,), jnp.float32), idx, valid)

  def test_poisoned_interpreter_catches_unwritten_rows(self):
    # the harness itself: tables that drop whole blocks on overflow, without the zeroing, leave rows unwritten; the
    # NaN-filled interpreter must show them (with the every-block guarantee every row is written: finite)
    t, k = 256, 96
    idx, valid = _causal_select(t, k, seed=32)
    q, c, kpe, do = _rand(32, t, t)
    sink = jnp.zeros((H,), jnp.float32)
    with mock.patch.object(S4, "KEEP_EVERY_BLOCK", False):
      m_drop, over, _ = _metas(idx, valid, t, nch=1, cap=16)
    self.assertTrue(over.any())
    (o, _, _, _), _ = _kernel(q, c, kpe, do, sink, m_drop, zero_dropped=False)
    self.assertTrue(np.isnan(_f32(o)).any())
    m_keep, _, _ = _metas(idx, valid, t, nch=1, cap=16)
    self.assert_finite(_kernel(q, c, kpe, do, sink, m_keep), "every block kept")

  def test_reference_comparison_is_sensitive(self):
    # the comparison has teeth: the same data with the selection moved by one key must fail it
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=35)
    q, c, kpe, do = _rand(35, t, t)
    sink = jnp.zeros((H,), jnp.float32)
    metas, _, _ = _metas(idx, valid, t)
    (o, _, _, _), _ = _kernel(q, c, kpe, do, sink, metas)
    shifted = jnp.where(valid & (idx > 0), idx - 1, idx)
    (o_r, _, _), _ = _reference(q, c, kpe, do, sink, shifted, valid)
    err = float(np.max(np.abs(_f32(o) - _f32(o_r))) / np.max(np.abs(_f32(o_r))))
    self.assertGreater(err, 0.1)

  def test_fused_kd_without_sink_and_empty_blocks(self):
    # the in-kernel KD (teacher from the kernel's staged rows, student kernels) on rows without keys under a -inf sink:
    # the teacher's lse without the sink is -inf there; loss and every gradient stay finite
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=36)
    valid = valid.at[64:96].set(False)
    q, c, kpe, do = _rand(36, t, t)
    metas, _, _ = _metas(idx, valid, t)
    r = np.random.default_rng(37)
    hi, di, nb = 4, 32, t // QB
    qi = jnp.asarray(r.standard_normal((nb, QB * hi, di)), jnp.float32)
    wi = jnp.asarray(r.standard_normal((nb, QB, hi)), jnp.float32)
    ki = jnp.asarray(r.standard_normal((t, di)), jnp.float32)

    def take(x_, rows_, n_):
      del n_
      return jnp.take(x_, rows_, axis=0)

    def kd_chunk(t_i, m_, a, b, kk):
      st = S4.make_kd_student(m_, t, gather=take, scatter=S4._scatter_keys_xla, interpret=INTERPRET)  # pylint: disable=protected-access
      return dsa_sparse.kd_loss_staged_chunk(t_i, m_, a, b, kk, student=st)

    with _cpu_kernels():
      fk = S4.make_sparse_mla_v4(H, return_lse=True, kd_chunk=kd_chunk)

      def loss(q_, c_, k_, s_, a, b, kk):
        o, _, _, _, kl, rows = fk(q_, c_, k_, s_, metas, a, b, kk)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + 0.5 * kl, rows

      sink = jnp.full((H,), -jnp.inf, jnp.float32)
      (val, rows), grads = jax.value_and_grad(loss, argnums=tuple(range(7)), has_aux=True)(q, c, kpe, sink, qi, wi, ki)
    self.assert_finite((val, grads), "fused KD")
    self.assertEqual(float(rows), float(np.asarray(valid).any(axis=1).sum()))  # rows with a key

  def test_fused_kd_with_a_dominant_sink(self):
    # a sink far above every selected logit: the forward's lse without the sink (the KD teacher's normalizer) underflows
    # under the running max that includes the sink; LSE_NS_OWN_MAX sums it under the max logit instead. Every
    # combination with the teacher from the backward kernel (TEACHER_IN_BWD) must stay finite; with the switch on and
    # the separate teacher pass the KL and its gradients match the XLA KD (stable softmax over the selected keys)
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=38)
    q, c, kpe, _ = _rand(38, t, t)
    metas, _, _ = _metas(idx, valid, t)
    r = np.random.default_rng(39)
    hi, di, nb = 4, 32, t // QB
    qi = jnp.asarray(r.standard_normal((nb, QB * hi, di)), jnp.float32)
    wi = jnp.asarray(r.standard_normal((nb, QB, hi)), jnp.float32)
    ki = jnp.asarray(r.standard_normal((t, di)), jnp.float32)

    def take(x_, rows_, n_):
      del n_
      return jnp.take(x_, rows_, axis=0)

    def kd_chunk(t_i, m_, a, b, kk):
      st = S4.make_kd_student(m_, t, gather=take, scatter=S4._scatter_keys_xla, interpret=INTERPRET)  # pylint: disable=protected-access
      return dsa_sparse.kd_loss_staged_chunk(t_i, m_, a, b, kk, student=st)

    def ref_kl(a, b, kk):
      return dsa_sparse.kd_loss_selected(
          q, c, kpe, None, None, a.reshape(t, hi, di), b.reshape(t, hi), kk, idx, valid, chunk=64
      )

    def kernel_kl(sink_v, own, tib, lane_stats=None, row_split=None):
      flags = {"LSE_NS_OWN_MAX": own, "TEACHER_IN_BWD": tib}
      if row_split is not None:
        flags["ROW_SPLIT"] = row_split
      with _cpu_kernels(**flags):
        fk = S4.make_sparse_mla_v4(H, return_lse=True, kd_chunk=kd_chunk, lane_stats=lane_stats)

        def kl_only(a, b, kk):
          return fk(q, c, kpe, jnp.full((H,), sink_v, jnp.float32), metas, a, b, kk)[4]

        return jax.value_and_grad(kl_only, argnums=(0, 1, 2))(qi, wi, ki)

    # the KD does not depend on the sink: the sink-0 kernel KD (checked against the XLA KD; the student's bf16
    # operands put them ~1e-4 apart) is the reference of the dominant-sink cases
    want, g_want = kernel_kl(0.0, False, False)
    x_want, xg_want = jax.value_and_grad(ref_kl, argnums=(0, 1, 2))(qi, wi, ki)
    self.assertAlmostEqual(float(want), float(x_want), delta=1e-3 * abs(float(x_want)))
    for name, a, b in zip(("qi", "wi", "ki"), g_want, xg_want):
      self.assert_rel(a, b, 5e-2, name)  # bf16 student operands vs the f32 XLA student
    for sink_v in (0.0, 90.0, 120.0):
      for own in (False, True):
        for tib in (False, True):
          with self.subTest(sink=sink_v, own_max=own, teacher_in_bwd=tib):
            got, g_got = kernel_kl(sink_v, own, tib)
            self.assert_finite((got, g_got), "KD")
            if (own and not tib) or sink_v == 0.0:
              self.assertAlmostEqual(float(got), float(want), delta=1e-5 * abs(float(want)))
              for name, a, b in zip(("qi", "wi", "ki"), g_got, g_want):
                self.assert_rel(a, b, 1e-4, name)
    # the switch under the other statistic layouts: lane-replicated (the production default) and one row group
    for lane_stats, row_split in ((True, None), (True, 1), (False, 1)):
      with self.subTest(sink=120.0, own_max=True, lane_stats=lane_stats, row_split=row_split):
        got, g_got = kernel_kl(120.0, True, False, lane_stats=lane_stats, row_split=row_split)
        self.assertAlmostEqual(float(got), float(want), delta=1e-5 * abs(float(want)))
        for name, a, b in zip(("qi", "wi", "ki"), g_got, g_want):
          self.assert_rel(a, b, 1e-4, name)

  def test_bitwise_deterministic(self):
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=19)
    q, c, kpe, do = _rand(19, t, t)
    metas, _, _ = _metas(idx, valid, t)
    sink = jnp.linspace(-1.0, 1.0, H, dtype=jnp.float32)
    self.assertEqual(_bytes(_kernel(q, c, kpe, do, sink, metas)), _bytes(_kernel(q, c, kpe, do, sink, metas)))


@pytest.mark.cpu_only
class DsaFallbackKernelGuardTest(_Base):
  """NaN guards of the TensorCore-only fallback (dsa_attention_impl='tc') and of the dropped-row zeroing."""

  def test_tc_fallback_without_sink_and_empty_rows(self):
    t, k = 128, 32
    idx, valid = _causal_select(t, k, seed=30)
    valid = valid.at[32:64].set(False)  # two query blocks without keys
    q, c, kpe, do = _rand(30, t, t)
    meta_f, meta_b = tc.build_meta(idx, valid, t, H, seg=SEG, qb=QB, num_parts=2)
    with (
        mock.patch.object(tc, "sparse_mla_fwd_v2", functools.partial(tc.sparse_mla_fwd_v2, interpret=INTERPRET)),
        mock.patch.object(tc, "sparse_mla_bwd_v2", functools.partial(tc.sparse_mla_bwd_v2, interpret=INTERPRET)),
    ):
      fn = dsa_sparse._tc_kernel_fn.__wrapped__(H)  # pylint: disable=protected-access
      for sink in (jnp.zeros((H,), jnp.float32), jnp.full((H,), -jnp.inf, jnp.float32)):
        with self.subTest(sink=float(sink[0])):

          def loss(q_, c_, k_, s_):
            o, lse = fn(q_, c_, k_, s_, meta_f, meta_b)
            return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse)

          (_, (o, lse)), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q, c, kpe, sink)
          (o_r, lse_r, _), grads_r = _reference(q, c, kpe, do, sink, idx, valid)
          self.assert_finite((o, lse, grads), "tc fallback")
          self.assert_rel(o, o_r, 2e-2, "o")
          np.testing.assert_allclose(_f32(lse), _f32(lse_r), atol=1e-3, rtol=1e-6)
          np.testing.assert_array_equal(_f32(o)[32:64], 0.0)
          for name, a, b in zip(("dq", "dc", "dk_pe", "dsink"), grads, grads_r):
            self.assert_rel(a, b, 2e-2, name)

  def test_zero_dropped_rows_without_sink(self):
    # capacity overflow on tables without the every-block guarantee, ZERO_DROPPED on, sink = -inf: the dropped rows'
    # lse is -inf and d sink = -sum exp(sink - lse) * delta must not take exp(-inf + inf)
    t, k = 256, 96
    idx, valid = _causal_select(t, k, seed=31)
    q, c, kpe, do = _rand(31, t, t)
    with mock.patch.object(S4, "KEEP_EVERY_BLOCK", False):
      metas, over, _ = _metas(idx, valid, t, nch=1, cap=16)
    self.assertTrue(over.any())
    sink = jnp.full((H,), -jnp.inf, jnp.float32)
    (o, lse, _, _), grads = _kernel(q, c, kpe, do, sink, metas, zero_dropped=True)
    self.assert_finite((o, grads), "zero_dropped")
    self.assertTrue(np.isneginf(_f32(lse)).any())  # the dropped rows read as empty rows: lse = sink


@pytest.mark.cpu_only
class DsaMetadataCornerCaseTest(_Base):
  """The union metadata: the Pallas union / sort kernels (production path) and its defenses."""

  def _selection(self, t, k, s, seed):
    idx, valid = _causal_select(t, k, seed=seed, qpos=np.arange(t) + (s - t))
    valid = np.array(valid)
    valid[: 2 * QB] = False  # empty blocks
    valid[5 * QB + 3, 1:] = False  # a one-key row
    return idx, jnp.asarray(valid)

  def test_union_kernels_match_the_reference_union(self):
    variants = {
        "union kernel": {},
        "compaction network": {"UNION_KERNEL": False},
        "key / position sort": {"UNION_KERNEL": False, "COMPACT_NET": False},
        "packed sort": {"UNION_KERNEL": False, "COMPACT_NET": False, "POS_COMPACT": False},
    }
    for t, k, qb, s in ((256, 64, 16, 512), (512, 128, 8, 512), (256, 64, 32, 300), (256, 64, 16, 70000)):
      idx, valid = self._selection(t, k, s, seed=t + k + qb)
      want = meta_lib.union_core(idx, valid, s, qb, SEG)
      for name, flags in variants.items():
        with self.subTest(t=t, k=k, qb=qb, s=s, variant=name), contextlib.ExitStack() as st:
          st.enter_context(mock.patch.object(bitonic, "INTERPRET", True))
          st.enter_context(mock.patch.object(S4, "BITONIC_META", True))
          for f, v in flags.items():
            st.enter_context(mock.patch.object(S4, f, v))
          got = S4._union_core_fast(idx, valid, s, qb, SEG)  # pylint: disable=protected-access
          for a, b, what in zip(got, want, ("ukey", "umem", "usize")):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=what)

  def test_out_of_range_valid_index_never_reaches_the_gather(self):
    # a broken selection (valid but negative / past the keys; the contract check names it) must not turn into an
    # out-of-range SparseCore gather (bounds checks are off there). With 64K keys or more the union keeps a negative
    # key as is (the 16-bit packed paths happen to drop it)
    t, k = 256, 32
    for s in (256, 70000):
      idx, valid = _causal_select(t, k, seed=33, qpos=np.arange(t) + (s - t))
      idx, valid = np.array(idx), np.array(valid)
      idx[40, 0] = -3
      idx[41, k - 1], valid[41, k - 1] = s + 7, True
      errs = S4.selection_errors(idx, valid, s)
      self.assertEqual(len(errs), 1)
      self.assertIn("2 rows, first row 40", errs[0])
      for name, union in (
          ("xla union", {}),
          ("union kernel", {"BITONIC_META": True}),
          ("compaction network", {"BITONIC_META": True, "UNION_KERNEL": False}),
      ):
        with self.subTest(s=s, union=name), contextlib.ExitStack() as st:
          st.enter_context(mock.patch.object(bitonic, "INTERPRET", True))
          for f, v in union.items():
            st.enter_context(mock.patch.object(S4, f, v))
          metas, _ = S4.chunk_metas_fast(jnp.asarray(idx), jnp.asarray(valid), s, H, num_chunks=2, seg=SEG, qb=QB, cap=48)
          for m in metas:
            rows = np.asarray(m.x_rows)
            self.assertTrue(((rows >= 0) & (rows < s)).all(), f"staged row index outside [0, {s}): {rows.min()}")
            keys = np.asarray(m.x_keys)
            self.assertTrue(((keys >= 0) & ((keys < s) | (keys == meta_lib.BIG))).all(), f"scatter key {keys.min()}")

    # and the broken entries select nothing: the kernel equals the reference on the in-range part of the selection
    for s in (256, 70000):
      with self.subTest(kernel_keys=s):
        idx, valid = _causal_select(t, k, seed=33, qpos=np.arange(t) + (s - t))
        idx, valid = np.array(idx), np.array(valid)
        idx[40, 0] = -3
        idx[41, k - 1], valid[41, k - 1] = s + 7, True
        q, c, kpe, do = _rand(33, t, s)
        in_range = valid & (idx >= 0) & (idx < s)
        metas, _, _ = _metas(jnp.asarray(idx), jnp.asarray(valid), s)
        sink = jnp.zeros((H,), jnp.float32)
        (o, lse, _, _), grads = _kernel(q, c, kpe, do, sink, metas)
        sel = jnp.asarray(np.where(in_range, idx, 0))
        (o_r, lse_r, _), grads_r = _reference(q, c, kpe, do, sink, sel, jnp.asarray(in_range))
        self.assert_finite((o, grads), "broken selection")
        self.assert_rel(o, o_r, 2e-2, "o")
        np.testing.assert_allclose(_f32(lse), _f32(lse_r), atol=1e-3)
        for name, a, b in zip(("dq", "dc", "dk_pe", "dsink"), grads, grads_r):
          self.assert_rel(a, b, 2e-2, name)

  def test_metadata_argument_checks(self):
    idx, valid = _causal_select(256, 16)
    with self.assertRaisesRegex(ValueError, "multiple of 128 lanes"):
      S4.chunk_metas_fast(idx, valid, 256, H, num_chunks=2, seg=96, qb=QB, cap=16)
    with self.assertRaisesRegex(ValueError, "bytes of SMEM"):
      S4.chunk_metas_fast(idx, valid, 256, H, num_chunks=2, seg=SEG, qb=QB, cap=40000)
    with self.assertRaisesRegex(ValueError, "must both be"):
      S4.chunk_metas_fast(idx, valid[:, :8], 256, H, num_chunks=2, seg=SEG, qb=QB, cap=16)
    metas, _, _ = _metas(idx, valid, 256)
    import dataclasses  # pylint: disable=import-outside-toplevel

    coarse = dataclasses.replace(metas[0], x_ranges_fine=None)
    q_blk = jnp.zeros((256 // QB, QB * H, 576), jnp.bfloat16)
    staged = jnp.zeros((metas[0].num_seg_cap * SEG, S4.W4), jnp.uint32)
    with self.assertRaisesRegex(ValueError, "statistics for 3 blocks"):
      S4.kd_teacher_staged(q_blk, staged, jnp.zeros((3, QB * H, 1), jnp.float32), metas[0], heads=H, interpret=True)
    with self.assertRaisesRegex(ValueError, "x_ranges_fine"):
      S4._require_fine_ranges(coarse)  # pylint: disable=protected-access

  def test_kd_kl_ignores_garbage_outside_the_valid_slots(self):
    # the student / teacher kernels never write segments past num_seg: whatever is there (NaN) must not reach the
    # loss or the gradient
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=34)
    metas, _, _ = _metas(idx, valid, t, nch=1, cap=64)
    m = metas[0]
    shape = (m.num_seg_cap, QB, SEG)
    vmask, live = dsa_sparse._chunk_valid(m, QB)  # pylint: disable=protected-access
    self.assertFalse(np.asarray(live).all())  # there are dead segments
    r = np.random.default_rng(34)
    teacher = jnp.where(vmask, jnp.asarray(r.uniform(0, 1, shape), jnp.float32), jnp.nan)
    logq = jnp.where(vmask, jnp.asarray(-r.uniform(0, 5, shape), jnp.float32), jnp.nan)
    kl, g = jax.value_and_grad(lambda lq: dsa_sparse.kl_from_logq(teacher, m, lq))(logq)
    self.assert_finite((kl, g), "KL from logq")
    np.testing.assert_array_equal(_f32(g)[~np.asarray(vmask)], 0.0)


def _indexer_inputs(seed, t, s, hi=4, d=32):
  r = np.random.default_rng(seed)
  qi = jnp.asarray(r.standard_normal((t, hi, d)), jnp.bfloat16)
  ki = jnp.asarray(r.standard_normal((s, d)), jnp.bfloat16)
  wi = jnp.asarray(r.standard_normal((t, hi)), jnp.float32)
  return qi, ki, wi


def _assert_selection_visible(test, idx, valid, qpos, qseg, kseg):
  """Every valid index is visible (causal, same document), strictly ascending, invalid entries only at the tail."""
  idx, valid = np.asarray(idx), np.asarray(valid)
  test.assertEqual(S4.selection_errors(idx, valid, int(np.max(qpos)) + 1 if kseg is None else len(kseg)), [])
  ok = idx <= np.asarray(qpos)[:, None]
  if qseg is not None:
    ok &= np.asarray(kseg)[idx] == np.asarray(qseg)[:, None]
  test.assertTrue((ok | ~valid).all(), "a selected key is not visible to its query")


def _native_topk(scores, k):
  """The native exact top-k rule per row: visible keys (score > NEG / 2) by descending score, ties by position."""
  out = []
  for row in np.asarray(scores):
    vis = np.nonzero(row > dsa_sparse.NEG * 0.5)[0]
    order = vis[np.lexsort((vis, -row[vis]))]
    out.append(np.sort(order[:k]))
  return out


@pytest.mark.cpu_only
class DsaTopkCornerCaseTest(_Base):
  """The indexer's chunked top-k (XLA scores) against the native exact top-k rule."""

  def _check(self, qi, wi, ki, qpos, qseg, kseg, k, q_chunk=64):
    """chunked_topk vs the native rule row by row; returns (idx, valid)."""
    idx, valid, cnt = dsa_sparse.chunked_topk(
        qi,
        wi,
        ki,
        jnp.asarray(qpos),
        jnp.asarray(qseg),
        jnp.asarray(kseg),
        topk=k,
        q_chunk=q_chunk,
        impl="xla",
        tq=64,
        tk=64,
    )
    scores = dsa_sparse.indexer_scores_xla(qi, wi, ki, jnp.asarray(qpos), jnp.asarray(qseg), jnp.asarray(kseg))
    want = _native_topk(scores, k)
    idx, valid = np.asarray(idx), np.asarray(valid)
    for row, w in enumerate(want):
      np.testing.assert_array_equal(idx[row][valid[row]], w, err_msg=f"row {row}")
    self.assertEqual(float(cnt[0]), float(cnt[1]))
    self.assertEqual(float(cnt[0]), float(sum(len(w) for w in want)))
    return idx, valid

  def test_short_rows_and_documents(self):
    t, k = 128, 16
    seg = np.r_[np.full(40, 1), np.full(1, 2), np.full(57, 3), np.zeros(30)].astype(np.int32)  # padding at the end
    qi, ki, wi = _indexer_inputs(20, t, t)
    _, valid = self._check(qi, wi, ki, np.arange(t), seg, seg, k)
    start = np.r_[0, np.nonzero(seg[1:] != seg[:-1])[0] + 1]  # first token of every run of equal segment ids
    doc0 = start[np.searchsorted(start, np.arange(t), side="right") - 1]
    np.testing.assert_array_equal(valid.sum(1), np.minimum(k, np.arange(t) - doc0 + 1))

  def test_all_scores_tie(self):
    t, k = 128, 16  # zero indexer queries: every visible key scores 0, the earliest k are taken
    qi, ki, wi = _indexer_inputs(21, t, t)
    seg = np.ones(t, np.int32)
    self._check(jnp.zeros_like(qi), wi, ki, np.arange(t), seg, seg, k)

  def test_few_keys_per_topk(self):
    t, s, k = 64, 96, 48  # s < 3 k: the positional tie rule path; queries at the end of the key range
    qi, ki, wi = _indexer_inputs(22, t, s)
    qi = qi.at[::3].set(0)  # some rows fully tied
    seg = np.ones(s, np.int32)
    self._check(qi, wi, ki, np.arange(t) + (s - t), seg[:t], seg, k, q_chunk=32)

  def test_radix_select_ties_are_selected_again_by_position(self):
    # the SparseCore radix select may return any members of a tie at the k-th value; exact_topk_radix must give the
    # native set (keys above the k-th value, then tied keys by position). Stand-in radix select: picks the LAST
    # members of every tie.
    def radix_last_ties(scores, topk, implementation, row_lengths=None):
      del implementation, row_lengths
      s_ = scores.shape[-1]
      pos = jnp.arange(s_, dtype=jnp.float32)[None, :]
      _, i = jax.lax.top_k(scores + pos * 1e-6 * jnp.where(scores > dsa_sparse.NEG * 0.5, 1.0, 0.0), topk)
      v = jnp.take_along_axis(scores, i, axis=-1)
      return jnp.where(v > dsa_sparse.NEG * 0.5, v, dsa_sparse.NEG), jnp.where(v > dsa_sparse.NEG * 0.5, i, 0)

    t, s, k = 64, 512, 16
    r = np.random.default_rng(24)
    scores = np.round(r.standard_normal((t, s)) * 2) / 2  # coarse values: many ties at the k-th value
    vis = np.arange(s)[None, :] <= (np.arange(t) + s - t)[:, None]
    scores = jnp.asarray(np.where(vis, scores, dsa_sparse.NEG), jnp.float32)
    with mock.patch.object(dsa_sparse, "_radix_topk", radix_last_ties):
      vals, idx, tied = dsa_sparse.exact_topk_radix(scores, k, "xla")
    self.assertGreater(float(tied), 0)
    want = _native_topk(scores, k)
    for row in range(t):
      np.testing.assert_array_equal(np.sort(np.asarray(idx)[row]), want[row], err_msg=f"row {row}")
      np.testing.assert_array_equal(np.sort(np.asarray(vals)[row]), np.sort(np.asarray(scores)[row][want[row]]))

  def test_context_parallel_rank_rows_match_the_global_selection(self):
    cp, t_glob, k = 4, 256, 16
    t = t_glob // cp
    qi, ki, wi = _indexer_inputs(23, t_glob, t_glob)
    seg = np.repeat([1, 2, 3], [100, 100, 56]).astype(np.int32)
    g_idx, g_valid, _ = dsa_sparse.chunked_topk(
        qi,
        wi,
        ki,
        jnp.arange(t_glob, dtype=jnp.int32),
        jnp.asarray(seg),
        jnp.asarray(seg),
        topk=k,
        q_chunk=64,
        impl="xla",
        tq=64,
        tk=64,
    )
    for lb in (False, True):
      for rank in (0, 1, cp - 1):
        qpos = np.asarray(dsa_sparse.local_token_index(t, cp, rank, lb))
        idx, valid, _ = dsa_sparse.chunked_topk(
            qi[qpos],
            wi[qpos],
            ki,
            jnp.asarray(qpos),
            jnp.asarray(seg[qpos]),
            jnp.asarray(seg),
            topk=k,
            q_chunk=32,
            impl="xla",
            tq=32,
            tk=64,
        )
        np.testing.assert_array_equal(np.asarray(idx), np.asarray(g_idx)[qpos], err_msg=f"lb={lb} rank={rank}")
        np.testing.assert_array_equal(np.asarray(valid), np.asarray(g_valid)[qpos])


@pytest.mark.cpu_only
class DsaIndexerKernelCornerCaseTest(_Base):
  """The indexer score kernel and the dense warm-up KD kernels against their XLA forms on packed documents with
  padding and a query offset (a CP rank > 0: more keys than queries, causal keys past the local rows)."""

  def _layout(self, t, s):
    seg = np.ones(s, np.int32)
    seg[100:101] = 2  # a one-token document
    seg[101:300] = 3
    seg[300:] = 0  # padding
    qpos = np.arange(t) + (s - t)
    return seg, qpos

  def test_indexer_scores_kernel_matches_xla(self):
    t, s = 128, 384
    seg, qpos = self._layout(t, s)
    qi, ki, wi = _indexer_inputs(50, t, s)
    args = (qi, wi, ki, jnp.asarray(qpos), jnp.asarray(seg[qpos]), jnp.asarray(seg))
    want = dsa_sparse.indexer_scores_xla(*args)
    got = dsa_sparse.indexer_scores_pallas(*args, tq=64, tk=128, interpret=INTERPRET)
    np.testing.assert_array_equal(_f32(got) <= dsa_sparse.NEG * 0.5, _f32(want) <= dsa_sparse.NEG * 0.5)
    vis = _f32(want) > dsa_sparse.NEG * 0.5
    np.testing.assert_allclose(_f32(got)[vis], _f32(want)[vis], rtol=1e-5, atol=1e-4)

  def test_dense_kd_kernels_match_xla(self):
    from maxtext.kernels.dsa import dense_kd  # pylint: disable=import-outside-toplevel

    t, s, h = 64, 256, 4
    seg, qpos = self._layout(t, s)
    seg[220:] = 0  # queries 192..219 in a document, 220..255 padding
    r = np.random.default_rng(51)
    qa = jnp.asarray(r.standard_normal((t, h, 576)) * 0.05, jnp.bfloat16)
    lat = jnp.asarray(r.standard_normal((s, 576)), jnp.bfloat16)
    qi, ki, wi = _indexer_inputs(52, t, s)
    qp, qs, ks = jnp.asarray(qpos), jnp.asarray(seg[qpos]), jnp.asarray(seg)

    def xla(qi_, wi_, ki_):
      return dsa_sparse.kd_dense_chunk(qa, qi_, wi_, qp, qs, lat, ki_, ks, k_block=64)

    def pallas(qi_, wi_, ki_):
      return dense_kd.kd_dense_pallas(qa, qi_, wi_, qp, qs, lat, ki_, ks, 16, 64, INTERPRET)

    v1, g1 = jax.value_and_grad(xla, argnums=(0, 1, 2))(qi, wi, ki)
    v2, g2 = jax.value_and_grad(pallas, argnums=(0, 1, 2))(qi, wi, ki)
    self.assert_finite((v2, g2), "dense KD kernels")
    self.assertAlmostEqual(float(v1), float(v2), delta=1e-4 * abs(float(v1)) + 1e-6)
    for name, a, b in zip(("qi", "wi", "ki"), g2, g1):
      self.assert_rel(a, b, 2e-2, name)


@pytest.mark.cpu_only
class DsaConfigValidationTest(unittest.TestCase):
  """The dsa_* config keys are checked when the config is built (MaxTextConfig.validate_dsa_sparse_attention)."""

  def test_bad_values_are_rejected(self):
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from tests.utils.test_helpers import get_test_config_path  # pylint: disable=import-outside-toplevel

    base = [
        None,
        get_test_config_path(),
        "run_name=dsa_config_test",
        "enable_checkpointing=False",
        "attention_type=mla",
        "attention=dot_product",
        "q_lora_rank=64",
        "use_indexer=True",
        "indexer_topk=8",
        "max_target_length=64",
        "dsa_sparse_attention=True",
    ]
    cfg = pyconfig.initialize(base)
    self.assertEqual((cfg.dsa_qb, cfg.dsa_seg), (32, 1024))
    bad = {
        "dsa_qb=33": "dsa_qb",
        "dsa_seg=100": "dsa_seg",
        "dsa_attention_impl=foo": "dsa_attention_impl",
        "dsa_topk_impl=radix": "dsa_topk_impl",
        "dsa_kernel_cost_us=[1.0]": "dsa_kernel_cost_us",
        "dsa_kd_fused=True": "dsa_kd_fused",
        "dsa_num_chunks=0": "dsa_num_chunks",
        "dsa_cap_frac=0": "dsa_cap_frac",
    }
    for override, key in bad.items():
      with self.subTest(override), self.assertRaisesRegex(Exception, key):
        pyconfig.initialize(base + [override])


@pytest.mark.tpu_only
class DsaKernelCornerCaseTpuTest(_Base):
  """The real kernels (SparseCore gather / scatter-add, compiled TensorCore kernels, Pallas union) on one device."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("needs a TPU")

  @staticmethod
  def _tpu_metas(idx, valid, s, nch=2):
    t, k = idx.shape
    nb_c = t // QB // nch
    cap = -(-nb_c * (-(-min(QB * k, s) // SEG) + 1) // 16) * 16
    metas, over = S4.chunk_metas_fast(idx, valid, s, H, num_chunks=nch, seg=SEG, qb=QB, cap=cap)
    return metas, np.asarray(over)

  def _tpu_kernel(self, q, c, kpe, do, sink, metas):
    """Compiled make_sparse_mla_v4 outputs and gradients (as _kernel, real kernels)."""
    fn = S4.make_sparse_mla_v4(H, return_lse=True)

    @jax.jit
    def run(q_, c_, k_, s_, m_):
      def loss(a, b, e, g):
        o, lse, mx, lns = fn(a, b, e, g, m_)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse, mx, lns)

      return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q_, c_, k_, s_)

    (_, outs), grads = run(q, c, kpe, sink, metas)
    return jax.block_until_ready((outs, grads))

  def _check(self, q, c, kpe, do, sink, idx, valid, g_tol=3e-2):
    """Real kernels vs the reference (as check_against_reference, TPU tolerances)."""
    metas, over = self._tpu_metas(idx, valid, c.shape[0])
    self.assertFalse(over.any())
    (o, lse, mx, _), grads = self._tpu_kernel(q, c, kpe, do, sink, metas)
    (o_r, lse_r, mx_r), grads_r = _reference(q, c, kpe, do, sink, idx, valid)
    self.assert_finite((o, lse, grads), "kernel")
    self.assert_rel(o, o_r, 2e-2, "o")
    np.testing.assert_allclose(_f32(lse), _f32(lse_r), atol=2e-3, rtol=1e-5)
    np.testing.assert_array_equal(np.isfinite(_f32(mx)), np.isfinite(_f32(mx_r)))
    for name, a, b in zip(("dq", "dc", "dk_pe", "dsink"), grads, grads_r):
      self.assert_rel(a, b, g_tol, name)
    return metas, (o, lse, mx), grads

  def test_corner_cases_against_the_reference(self):
    t, k = 256, 32
    r = np.random.default_rng(40)
    cases = {}
    idx, valid = _causal_select(t, k, seed=40)
    cases["blocks without keys, no sink"] = (
        idx,
        valid.at[96:128].set(False).at[:16].set(False),
        jnp.full((H,), -jnp.inf, jnp.float32),
        t,
    )
    cases["every query the same keys"] = (
        *_select([np.arange(min(k, i + 1)) for i in range(t)], k),
        jnp.zeros((H,), jnp.float32),
        t,
    )
    cases["sink extremes"] = (idx, valid, jnp.asarray([-jnp.inf, -1e4, -50.0, 0.0, 3.0, 50.0, 1e4, 1e30], jnp.float32), t)
    for s in (384, 1000):  # more keys than queries (a CP rank > 0); 1000: not a multiple of 128
      i2, v2 = _causal_select(t, k, seed=s, qpos=np.arange(t) + (s - t))
      cases[f"{s} keys, query offset"] = (i2, v2, jnp.asarray(r.standard_normal(H), jnp.float32), s)
    for name, (idx_, valid_, sink, s_) in cases.items():
      with self.subTest(name):
        q, c, kpe, do = _rand(42, t, s_)
        self._check(q, c, kpe, do, sink, idx_, valid_)

  def test_bitwise_deterministic(self):
    t, k = 256, 48
    idx, valid = _select([np.arange(min(k, i + 1)) for i in range(t)], k)  # hot keys: many adds per dKV row
    q, c, kpe, do = _rand(43, t, t)
    metas, _ = self._tpu_metas(idx, valid, t)
    sink = jnp.linspace(-1.0, 1.0, H, dtype=jnp.float32)
    a = self._tpu_kernel(q, c, kpe, do, sink, metas)
    b = self._tpu_kernel(q, c, kpe, do, sink, metas)
    self.assertEqual(_bytes(a), _bytes(b))

  def test_sparsecore_scatter_add_matches_segment_sum(self):
    r = np.random.default_rng(44)
    t, k, s = 256, 32, 1000
    idx, valid = _causal_select(t, k, seed=44, qpos=np.arange(t) + (s - t))
    metas, _ = self._tpu_metas(idx, valid, s, nch=1)
    m = metas[0]
    rows = m.num_seg_cap * SEG
    dl = jnp.asarray(r.standard_normal((rows, S4.DLW)), jnp.float32)
    keys = S4.scatter_rows(m, s)
    ok = np.asarray(keys) < s
    want = np.zeros((s, 576), np.float64)
    np.add.at(want, np.asarray(keys)[ok], np.asarray(dl, np.float64)[ok, :576])
    det = jax.jit(lambda d: S4.sc_scatter_add_det([d], [keys], [m.x_ranges_fine], s))
    multi = jax.jit(lambda d: S4.sc_scatter_add_multi([d], [keys], s, seg=SEG, ranges=[S4.block_ranges(m, s)]))
    for name, fn in (("det", det), ("multi", multi)):
      with self.subTest(name):
        got = np.asarray(fn(dl))[:s, :576]
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-4)
    self.assertEqual(np.asarray(det(dl)).tobytes(), np.asarray(det(dl)).tobytes())

  def test_union_kernels_compiled_match_the_reference_union(self):
    # the Pallas union / compaction kernels compiled (production path) against the XLA reference union
    for t, k, qb, s in ((512, 64, 16, 1024), (512, 128, 32, 70000)):
      with self.subTest(t=t, k=k, qb=qb, s=s):
        idx, valid = _causal_select(t, k, seed=t + qb, qpos=np.arange(t) + (s - t))
        valid = valid.at[: 2 * qb].set(False)
        got = jax.jit(lambda i, v, s_=s, qb_=qb: S4._union_core_fast(i, v, s_, qb_, SEG))(idx, valid)  # pylint: disable=protected-access
        want = meta_lib.union_core(idx, valid, s, qb, SEG)
        for a, b, what in zip(got, want, ("ukey", "umem", "usize")):
          np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=what)

  def test_tc_fallback_compiled_without_sink_and_empty_rows(self):
    t, k = 256, 32
    idx, valid = _causal_select(t, k, seed=46)
    valid = valid.at[32:64].set(False)
    q, c, kpe, do = _rand(46, t, t)
    meta_f, meta_b = tc.build_meta(idx, valid, t, H, seg=SEG, qb=QB, num_parts=2)
    fn = dsa_sparse._tc_kernel_fn(H)  # pylint: disable=protected-access
    sink = jnp.full((H,), -jnp.inf, jnp.float32)

    @jax.jit
    def run(q_, c_, k_, s_):
      def loss(a, b, e, g):
        o, lse = fn(a, b, e, g, meta_f, meta_b)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse)

      return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q_, c_, k_, s_)

    (_, (o, lse)), grads = run(q, c, kpe, sink)
    (o_r, _, _), grads_r = _reference(q, c, kpe, do, sink, idx, valid)
    self.assert_finite((o, lse, grads), "tc fallback")
    self.assert_rel(o, o_r, 2e-2, "o")
    np.testing.assert_array_equal(_f32(o)[32:64], 0.0)
    for name, a, b in zip(("dq", "dc", "dk_pe", "dsink"), grads, grads_r):
      self.assert_rel(a, b, 3e-2, name)

  def test_capacity_overflow_and_replay(self):
    # real kernels: on overflow every block keeps its first segments (finite, equal to the reference on the kept keys);
    # the replay capacity gives bitwise the outputs of a larger one
    t, k = 256, 96
    idx, valid = _causal_select(t, k, seed=47)
    q, c, kpe, do = _rand(47, t, t)
    sink = jnp.zeros((H,), jnp.float32)
    m_over, over, need = S4.chunk_metas_fast(idx, valid, t, H, num_chunks=1, seg=SEG, qb=QB, cap=16, return_need=True)
    self.assertTrue(np.asarray(over).any())
    need = int(need)
    m = m_over[0]
    nseg = np.bincount(np.asarray(m.seg_group)[: int(m.num_seg)], minlength=t // QB)
    rows = np.asarray(m.x_rows).reshape(-1, SEG)
    mem = np.asarray(m.x_mem)[:, 0, :]
    kept = np.zeros((t, t), bool)  # [query, key] kept by the capped tables
    for sgi in range(int(m.num_seg)):
      b = int(np.asarray(m.seg_group)[sgi])
      for j in range(SEG):
        for r in range(QB):
          if (mem[sgi, j] >> r) & 1:
            kept[b * QB + r, rows[sgi, j]] = True
    self.assertTrue((nseg >= 1).all())
    idx_np, valid_np = np.asarray(idx), np.asarray(valid)
    valid_kept = valid_np & kept[np.arange(t)[:, None], idx_np]
    self.assertLess(int(valid_kept.sum()), int(valid_np.sum()))
    (o, lse, _, _), grads = self._tpu_kernel(q, c, kpe, do, sink, m_over)
    (o_r, lse_r, _), _ = _reference(q, c, kpe, do, sink, idx, jnp.asarray(valid_kept))
    self.assert_finite((o, lse, grads), "overflow")
    self.assert_rel(o, o_r, 2e-2, "o")
    np.testing.assert_allclose(_f32(lse), _f32(lse_r), atol=2e-3, rtol=1e-5)
    m_fit, over_fit = S4.chunk_metas_fast(idx, valid, t, H, num_chunks=1, seg=SEG, qb=QB, cap=-(-need // 16) * 16)
    m_big, _ = S4.chunk_metas_fast(idx, valid, t, H, num_chunks=1, seg=SEG, qb=QB, cap=-(-need // 16) * 16 + 32)
    self.assertFalse(np.asarray(over_fit).any())
    self.assertEqual(
        _bytes(self._tpu_kernel(q, c, kpe, do, sink, m_fit)), _bytes(self._tpu_kernel(q, c, kpe, do, sink, m_big))
    )

  def test_sparsecore_gather_matches_take(self):
    r = np.random.default_rng(45)
    x = jnp.asarray(r.integers(0, 2**32, (3000, S4.W4), dtype=np.uint64).astype(np.uint32))
    idx = jnp.asarray(r.integers(0, 3000, (8192,)), jnp.int32)
    for n_valid in (2048, 2048 + 5, 8192):
      with self.subTest(n_valid=n_valid):
        got = np.asarray(jax.jit(lambda a, b, n=n_valid: S4.sc_gather(a, b, n))(x, idx))
        n_rows = -(-n_valid // 2048) * 2048  # rows written: n_valid rounded up to the gather chunk
        np.testing.assert_array_equal(got[:n_rows], np.asarray(x)[np.asarray(idx)][:n_rows])


if __name__ == "__main__":
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  unittest.main()
