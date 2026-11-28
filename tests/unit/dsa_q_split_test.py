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

"""dsa_q_split against the shipped form, bitwise (CPU).

dsa_q_split: the sparse MLA kernels take the absorbed query as (q_lat [.., 512], q_pe [.., 64]) and return dQ as the
same pair. Checked bitwise against the one [.., 576] query: the kernel (o, lse, max logit, lse without the sink, dq,
dc, dk_pe, d sink) on causal multi-document selections at context-parallel ranks 1 / 2 (load-balanced or not) under
the kernel variants (fused / unfused operand, sub-tiles, row groups); the in-kernel KD (teacher, student, KL and their
gradients, separate teacher pass or the backward kernel's) and kd_teachers; and attention() on a 1- and a 2-device
context mesh with and without the KD paths.

The TensorCore kernels run in Pallas interpret mode, the SparseCore gather is jnp.take and the SparseCore scatter-add an
XLA segment-sum (as dsa_sparse_kernel_test.py).
"""

import contextlib
import functools
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.kernels.dsa import sparse_mla_sc as S4
from maxtext.layers import dsa_sparse

T, H, K, QB, SEG, NCH = 256, 8, 32, 16, 128, 2
HI, DI = 4, 32


def _interpret(fn):
  def call(*a, **k):
    return fn(*a, **{**k, "interpret": True})

  return call


def _scatter_xla(dls, keyss, num_keys, *, seg=None, ranges=None, init=None, **_):
  del seg, ranges
  out = jnp.zeros((num_keys, dls[0].shape[1]), jnp.float32) if init is None else init[:num_keys]
  for dl, keys in zip(dls, keyss):
    ok = keys < num_keys
    out = out + jax.ops.segment_sum(jnp.where(ok[:, None], dl, 0.0), jnp.where(ok, keys, 0), num_segments=num_keys)
  return out


def _take(x, idx, n_valid=None, **_):
  del n_valid
  return jnp.take(x, idx, axis=0)


@contextlib.contextmanager
def _cpu_kernels(**flags):
  """Every DSA kernel in interpret mode, the SparseCore gather / scatter-add as XLA, extra module flags."""
  patches = {
      "BITONIC_META": False,
      "DET_SCATTER": False,
      "fwd_staged": functools.partial(S4.fwd_staged, interpret=True),
      "bwd_staged": functools.partial(S4.bwd_staged, interpret=True),
      "kd_teacher_staged": functools.partial(S4.kd_teacher_staged, interpret=True),
      "kd_student_fwd": _interpret(S4.kd_student_fwd),
      "kd_student_bwd": _interpret(S4.kd_student_bwd),
      "kd_student_bwd_from_logq": _interpret(S4.kd_student_bwd_from_logq),
      "kd_student_fwd_stats": _interpret(S4.kd_student_fwd_stats),
      "sc_gather": _take,
      "sc_scatter_add_multi": _scatter_xla,
  }
  patches.update(flags)
  with contextlib.ExitStack() as st:
    for name, val in patches.items():
      st.enter_context(mock.patch.object(S4, name, val))
    yield


def _selection(t, s, qpos, seed, empty_rows=()):
  """Causal top-K per row inside its document (3 documents over the s keys: near keys plus random far ones)."""
  r = np.random.default_rng(seed)
  bounds = np.array([0, int(s * 0.3), int(s * 0.65), s])
  idx = np.zeros((t, K), np.int32)
  valid = np.zeros((t, K), bool)
  for i in range(t):
    if i in empty_rows:
      continue
    p = int(qpos[i])
    d0 = int(bounds[np.searchsorted(bounds, p, side="right") - 1])
    n = min(K, p - d0 + 1)
    near = np.arange(max(d0, p - n // 2 + 1), p + 1)
    rest = np.setdiff1d(np.arange(d0, p + 1), near)
    far = r.choice(rest, n - len(near), replace=False) if n > len(near) else np.array([], int)
    sel = np.sort(np.concatenate([near, far]))[:n]
    idx[i, : len(sel)] = sel
    valid[i, : len(sel)] = True
  return jnp.asarray(idx), jnp.asarray(valid)


def _metas(idx, valid, s, cap=64):
  with mock.patch.object(S4, "BITONIC_META", False):
    metas, over, _ = S4.chunk_metas_fast(idx, valid, s, H, num_chunks=NCH, seg=SEG, qb=QB, cap=cap, return_need=True)
  assert not np.asarray(over).any()
  return metas


def _rand(seed, *shapes):
  r = np.random.default_rng(seed)
  return [jnp.asarray(r.standard_normal(sh).astype(np.float32)) for sh in shapes]


def _split(q):
  return (q[..., :512], q[..., 512:])


def _bytes(tree):
  return [np.asarray(a).tobytes() for a in jax.tree.leaves(tree)]


RANKS = ((1, 0, False), (2, 0, False), (2, 1, False), (2, 0, True), (2, 1, True))  # (cp, rank, load_balanced)
VARIANTS = ({}, {"FUSE": False}, {"SUBT_BWD": 1}, {"ROW_SPLIT": 1}, {"LANE_STATS": True})


@pytest.mark.cpu_only
class DsaQSplitKernelTest(unittest.TestCase):
  """make_sparse_mla_v4 with the split query against the whole query: every output and gradient bitwise."""

  def _case(self, cp, rank, lb, seed):
    s = T * cp
    qpos = np.asarray(dsa_sparse.local_token_index(T, cp, rank, lb))
    idx, valid = _selection(T, s, qpos, seed, empty_rows=(3, 40, 41, 200))
    q, c, kpe, do, sink = _rand(seed + 1, (T, H, 576), (s, 512), (s, 64), (T, H, 512), (H,))
    return (q * 0.05).astype(jnp.bfloat16), c.astype(jnp.bfloat16), kpe.astype(jnp.bfloat16), do, sink, idx, valid

  @staticmethod
  def _run(fn, q_lat, q_pe, c, kpe, sink, do, metas, split):
    def loss(qa, qp, c_, k_, s_):
      q_ = (qa, qp) if split else jnp.concatenate([qa, qp], axis=-1)
      o, lse, mx, lns = fn(q_, c_, k_, s_, metas)
      return jnp.sum(o.astype(jnp.float32) * do), (o, lse, mx, lns)

    return jax.jit(jax.value_and_grad(loss, argnums=tuple(range(5)), has_aux=True))(q_lat, q_pe, c, kpe, sink)

  def test_outputs_and_gradients_bitwise(self):
    for cp, rank, lb in RANKS:
      q, c, kpe, do, sink, idx, valid = self._case(cp, rank, lb, seed=10 * cp + rank + (5 if lb else 0))
      metas = _metas(idx, valid, c.shape[0])
      for flags in VARIANTS:
        with self.subTest(cp=cp, rank=rank, load_balanced=lb, flags=flags), _cpu_kernels(**flags):
          fn = S4.make_sparse_mla_v4(H, reverse_bwd=True, residual_name="dsa_residuals", return_lse=True)
          want = self._run(fn, *_split(q), c, kpe, sink, do, metas, split=False)
          got = self._run(fn, *_split(q), c, kpe, sink, do, metas, split=True)
          self.assertEqual(_bytes(got), _bytes(want))
          self.assertTrue(np.isfinite(np.asarray(got[1][0], np.float32)).all())

  def test_kd_teachers_bitwise(self):
    q, c, kpe, _, sink, idx, valid = self._case(2, 1, True, seed=31)
    metas = _metas(idx, valid, c.shape[0])
    with _cpu_kernels():
      fn = S4.make_sparse_mla_v4(H, return_lse=True)
      lns = fn(q, c, kpe, sink, metas)[3]
      want = S4.kd_teachers(q, c, kpe, lns, metas, heads=H)
      got = S4.kd_teachers(_split(q), c, kpe, lns, metas, heads=H)
    self.assertEqual(_bytes(got), _bytes(want))
    for i, m in enumerate(metas):  # segments past num_seg are not written
      live = np.arange(m.num_seg_cap) < int(m.num_seg)
      self.assertGreater(float(np.sum(np.asarray(want[i])[live])), 0.0)

  def test_in_kernel_kd_bitwise(self):
    # the sparse KD inside the kernel (teacher on the staged rows, Pallas student, KL): loss and the gradients of q, c,
    # k_pe, sink and the indexer inputs, with the separate teacher pass and with the backward kernel's teacher
    for cp, rank, lb in ((1, 0, False), (2, 1, True)):
      q, c, kpe, do, sink, idx, valid = self._case(cp, rank, lb, seed=40 + rank)
      s = c.shape[0]
      metas = _metas(idx, valid, s)
      nb = T // QB
      qi, wi, ki = _rand(41, (nb, QB * HI, DI), (nb, QB, HI), (s, DI))

      def kd_chunk(t_i, m_, a, b, kk, s=s):
        scatter = S4._scatter_keys_xla  # pylint: disable=protected-access
        st = S4.make_kd_student(m_, s, gather=_take, scatter=scatter, interpret=True)
        return dsa_sparse.kd_loss_staged_chunk(t_i, m_, a, b, kk, student=st)

      for tib in (False, True):
        with self.subTest(cp=cp, rank=rank, teacher_in_bwd=tib), _cpu_kernels(TEACHER_IN_BWD=tib):
          fk = S4.make_sparse_mla_v4(H, return_lse=True, reverse_bwd=True, kd_chunk=kd_chunk)
          outs = []
          for split in (False, True):

            def loss(qa, qp, c_, k_, s_, a, b, kk, split=split):
              q_ = (qa, qp) if split else jnp.concatenate([qa, qp], axis=-1)
              o, _, _, _, kl, rows = fk(q_, c_, k_, s_, metas, a, b, kk)
              return jnp.sum(o.astype(jnp.float32) * do) + 0.5 * kl, (kl, rows)

            vg = jax.jit(jax.value_and_grad(loss, argnums=tuple(range(8)), has_aux=True))
            outs.append(vg(*_split(q), c, kpe, sink, qi, wi, ki))
          self.assertEqual(_bytes(outs[1]), _bytes(outs[0]))
          self.assertGreater(float(outs[0][0][1][0]), 0.0)


def _cfg(**kw):
  base = {
      "dsa_attention_impl": "kernel",
      "dsa_qb": QB,
      "dsa_num_chunks": NCH,
      "dsa_indexer_fp32_scores": False,
      "dsa_zero_dropped": False,
      "dsa_lane_stats": True,
      "dsa_kd_fused": True,
      "dsa_kd_teacher_in_bwd": False,
      "dsa_kd_student_saved_logq": False,
      "dsa_kd_student_fused_teacher": False,
      "dsa_kd_student_sc_scatter": False,
      "indexer_loss_scaling_factor": 0.1,
      "dsa_sc_cores": 0,
      "dsa_kernel_cost_us": (),
  }
  base.update(kw)
  return types.SimpleNamespace(**base)


@pytest.mark.cpu_only
class DsaQSplitAttentionTest(unittest.TestCase):
  """attention() with q_abs = (q_lat, q_pe) against the [.., 576] q, on a 1- and a 2-device context mesh."""

  def _inputs(self, cp, seed):
    s = T * cp
    idxs, valids, metas = [], [], []
    for rank in range(cp):
      qpos = np.asarray(dsa_sparse.local_token_index(T, cp, rank, False))
      idx, valid = _selection(T, s, qpos, seed + rank, empty_rows=(7, 100))
      idxs.append(idx)
      valids.append(valid)
      metas.append(_metas(idx, valid, s))
    q, c, kpe, do, sink, qi, wi, ki = _rand(
        seed + 9, (1, cp * T, H, 576), (s, 512), (s, 64), (1, cp * T, H, 512), (H,), (1, cp * T, HI, DI),
        (1, cp * T, HI), (s, DI)
    )
    copies = lambda x: jnp.broadcast_to(x[None, None], (1, cp) + x.shape)  # noqa: E731  one copy per device (kv_spec)
    return types.SimpleNamespace(
        q=(q * 0.05).astype(jnp.bfloat16),
        c=copies(c.astype(jnp.bfloat16)),
        kpe=copies(kpe.astype(jnp.bfloat16)),
        do=do.astype(jnp.bfloat16),
        sink=sink,
        idx=jnp.concatenate(idxs)[None],
        valid=jnp.concatenate(valids)[None],
        m_dev=jax.tree.map(lambda *z: jnp.stack(z)[:, None], *metas),
        qi=qi,
        wi=wi,
        ki=copies(ki),
    )

  def _vg(self, cfg, x, cp, mode, split):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:cp]), ("ctx",))
    mi = dsa_sparse.MeshInfo(mesh=mesh, batch_axes=None, ctx_axis="ctx", cp=cp, load_balanced=False, all_axes=("ctx",))

    def loss(qa, qp, c, kpe, sink, qi, wi, ki):  # pylint: disable=too-many-positional-arguments
      q = (qa, qp) if split else jnp.concatenate([qa, qp], axis=-1)
      kd = (qi, wi, ki) if mode != "plain" else None
      outs = dsa_sparse.attention(
          mi, cfg, q, c, kpe, sink, x.idx, x.valid, x.m_dev, kv_full=True, kd=kd, kd_return_logq=mode == "logq"
      )
      o = outs[0]
      l = jnp.sum(o.astype(jnp.float32) * x.do.astype(jnp.float32))
      if mode != "plain":
        l = l + outs[3]
      if mode == "logq":
        l = l + 0.3 * jnp.sum(jnp.where(jnp.isfinite(outs[4]), outs[4], 0.0)) / jnp.maximum(jnp.sum(outs[5]), 1.0)
      return l, (outs[1], outs[2])

    vg = jax.jit(jax.value_and_grad(loss, argnums=tuple(range(8)), has_aux=True))
    return vg(*_split(x.q), x.c, x.kpe, x.sink, x.qi, x.wi, x.ki)

  def test_attention_bitwise(self):
    modes = {
        "plain": {},
        "fused_kd": {},
        "logq": {"dsa_kd_student_saved_logq": True, "dsa_kd_student_fused_teacher": True},
    }
    for cp in (1, 2):
      if len(jax.devices()) < cp:
        continue
      x = self._inputs(cp, seed=50 + cp)
      for mode, kw in modes.items():
        with self.subTest(cp=cp, mode=mode), _cpu_kernels():
          cfg = _cfg(**kw)
          want = self._vg(cfg, x, cp, mode, split=False)
          got = self._vg(cfg, x, cp, mode, split=True)
          self.assertEqual(_bytes(got), _bytes(want))
          self.assertTrue(np.isfinite(float(want[0][0])))


if __name__ == "__main__":
  unittest.main()
