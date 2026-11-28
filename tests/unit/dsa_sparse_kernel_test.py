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

"""Unit tests of the DSA sparse MLA kernel (kernels/dsa/sparse_mla_sc.py).

CPU tests run the TensorCore kernels in Pallas interpret mode, with the SparseCore gather replaced by jnp.take and
the SparseCore scatter-add by an XLA segment-sum (the SparseCore kernels themselves need a TPU). They cover: the
forward against the XLA reference; the online-softmax NaN guard (no sink, rows without a selected key); capacity
overflow without replay (every query block keeps a segment; without that guarantee, never-visited rows read as empty
rows); the returned statistics carry no gradient; argument
and selection-contract checks; and scheduling-only switches leaving every output bitwise unchanged.
"""

import contextlib
import functools
import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.kernels.dsa import meta as meta_lib
from maxtext.kernels.dsa import sparse_mla_sc as S4
from maxtext.layers import dsa_sparse

T, H, K, QB, SEG, NCH = 256, 8, 32, 16, 128, 2
S = T


def _scatter_xla(dls, keyss, num_keys, *, seg, ranges=None, init=None, **_):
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
      "fwd_staged": functools.partial(S4.fwd_staged, interpret=True),
      "bwd_staged": functools.partial(S4.bwd_staged, interpret=True),
      "kd_teacher_staged": functools.partial(S4.kd_teacher_staged, interpret=True),
      "sc_gather": lambda x, idx, n_valid, **_: jnp.take(x, idx, axis=0),
      "sc_scatter_add_multi": _scatter_xla,
  }
  patches.update(flags)
  with contextlib.ExitStack() as st:
    for name, val in patches.items():
      st.enter_context(mock.patch.object(S4, name, val))
    yield


def _inputs(seed=0, empty_rows=(), k=K):
  """Random q / c / k_pe / dO / sink and a causal selection (half nearest keys, half random) with empty_rows
  selecting nothing."""
  r = np.random.default_rng(seed)
  f = lambda *s: jnp.asarray(r.standard_normal(s).astype(np.float32))  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  q = (f(T, H, 576) * 0.05).astype(jnp.bfloat16)
  c, kpe = f(S, 512).astype(jnp.bfloat16), f(S, 64).astype(jnp.bfloat16)
  do = f(T, H, 512).astype(jnp.bfloat16)
  sink = f(H)
  idx = np.zeros((T, k), np.int32)
  valid = np.zeros((T, k), bool)
  for t in range(T):
    if t in empty_rows:
      continue
    n = min(k, t + 1)
    near = np.arange(max(0, t - n // 2 + 1), t + 1)
    far = r.choice(max(1, t + 1 - len(near)), n - len(near), replace=False) if n > len(near) else np.array([], int)
    sel = np.sort(np.unique(np.concatenate([near, far])))[:n]
    idx[t, : len(sel)] = sel
    valid[t, : len(sel)] = True
  return q, c, kpe, do, sink, jnp.asarray(idx), jnp.asarray(valid)


def _metas(idx, valid, cap=64, nch=NCH):
  with mock.patch.object(S4, "BITONIC_META", False):  # the bitonic union kernels are compiled-only (TPU)
    metas, over, need = S4.chunk_metas_fast(idx, valid, S, H, num_chunks=nch, seg=SEG, qb=QB, cap=cap, return_need=True)
  return metas, np.asarray(over), int(need)


def _staged_fwd_bwd(q, c, kpe, do, sink, metas, with_max):
  """fwd_staged + bwd_staged over all chunks (interpret); partial dL rows past num_seg are never written: cut."""
  x = S4.pack_latent384(c, kpe)
  q_blk = q.reshape(T // QB, QB * H, 576)
  tcn = T // NCH
  prev = None
  for i, m in enumerate(metas):
    staged = jnp.take(x, S4.staged_indices(m, S), axis=0)
    prev = S4.fwd_staged(
        q_blk,
        staged,
        sink,
        m,
        heads=H,
        out_f32=True,
        blk_off=i * (tcn // QB),
        prev=prev,
        with_max=with_max,
        blocked=True,
        interpret=True,
    )
  o, lse = prev
  delta = jnp.sum(do.reshape(o.shape[0], o.shape[1], 512).astype(jnp.float32) * o, -1, keepdims=True)
  dq, dls = None, []
  for i, m in enumerate(metas):
    staged = jnp.take(x, S4.staged_indices(m, S), axis=0)
    dq, dl = S4.bwd_staged(
        q_blk,
        staged,
        m,
        lse[..., :1],
        delta,
        do.reshape(T // QB, QB * H, 512),
        heads=H,
        blk_off=i * (tcn // QB),
        prev=dq,
        blocked=True,
        interpret=True,
    )
    dls.append(dl[: int(m.num_seg) * SEG])
  return o.reshape(T, H, 512), lse.reshape(T, H, -1), dq, dls


def _v4_value_and_grad(q, c, kpe, do, sink, metas, **kw):
  """Whole make_sparse_mla_v4 (return_lse): outputs and the gradients of sum(o * do) w.r.t. (q, c, k_pe, sink)."""
  fn = S4.make_sparse_mla_v4(H, return_lse=True, **kw)

  def loss(q_, c_, k_, s_):
    o, lse, mx, lns = fn(q_, c_, k_, s_, metas)
    return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), (o, lse, mx, lns)

  (_, outs), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q, c, kpe, sink)
  return outs, grads


def _bytes(tree):
  return [np.asarray(jnp.asarray(a, jnp.float32)).tobytes() for a in jax.tree.leaves(tree)]


@pytest.mark.cpu_only
class DsaSparseKernelCpuTest(unittest.TestCase):
  """Interpret-mode tests (CPU)."""

  def test_forward_matches_reference(self):
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    o, lse, _, _ = _staged_fwd_bwd(q, c, kpe, do, sink, metas, with_max=True)
    o_ref, lse_ref, mx_ref = dsa_sparse.sparse_attention_ref(q, c, kpe, sink, idx, valid)
    np.testing.assert_allclose(o, o_ref.astype(jnp.float32), atol=2e-2)
    np.testing.assert_allclose(lse[..., 0], lse_ref, atol=1e-3)
    np.testing.assert_allclose(lse[..., 1], mx_ref, atol=1e-3)

  def test_finite_sink_init_is_exact(self):
    sink = jnp.asarray([-3.0, 0.0, 2.5, -1e30], jnp.float32)
    m0, l0 = S4._init_ml(sink)  # pylint: disable=protected-access
    np.testing.assert_array_equal(m0, sink)
    np.testing.assert_array_equal(l0, jnp.ones_like(sink))
    acc, l, m = jnp.ones((4, 8)) * 3.0, jnp.asarray([[2.0], [0.5], [0.0], [1.0]]), jnp.zeros((4, 1))
    o, lse = S4._finish(acc, l, m)  # pylint: disable=protected-access
    rows = np.asarray([0, 1, 3])
    np.testing.assert_array_equal(o[rows], (acc / l)[rows])
    np.testing.assert_array_equal(o[2], jnp.zeros(8))
    self.assertTrue(bool(jnp.all(jnp.isfinite(lse))))

  def test_no_sink_rows_without_keys_stay_finite(self):
    empty = range(96, 128)  # two whole query blocks select nothing
    q, c, kpe, do, _, idx, valid = _inputs(empty_rows=empty)
    sink = jnp.full((H,), -jnp.inf, jnp.float32)
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    for with_max in (False, True):
      o, lse, dq, dls = _staged_fwd_bwd(q, c, kpe, do, sink, metas, with_max)
      for a in (o, lse[..., 0], dq, *dls):
        self.assertTrue(bool(jnp.all(jnp.isfinite(a))))
      np.testing.assert_array_equal(o[96:128], 0.0)

  def test_overflow_without_replay_keeps_every_block(self):
    # one chunk of 16 blocks, each needing up to S / SEG = 2 segments: more than the minimum capacity of 16
    q, c, kpe, do, sink, idx, valid = _inputs(k=96)
    metas, over, need = _metas(idx, valid, cap=16, nch=1)
    self.assertTrue(over.any() and need > 16, (over, need))
    m = metas[0]
    ns = int(m.num_seg)
    grp = np.asarray(m.seg_group)[:ns]
    nseg = np.bincount(grp, minlength=T // QB)
    self.assertTrue((nseg >= 1).all(), nseg)  # every block visited
    # the keys each block kept: the first nseg * SEG slots of its union
    ukey = np.asarray(m.ukey).reshape(T // QB, -1)
    kept = np.zeros((T // QB, S), bool)
    for b in range(T // QB):
      kk = ukey[b, : nseg[b] * SEG]
      kept[b, kk[kk < S]] = True
    idx_np, valid_np = np.asarray(idx), np.asarray(valid)
    valid_kept = valid_np & kept[np.arange(T)[:, None] // QB, idx_np]
    self.assertLess(int(valid_kept.sum()), int(valid_np.sum()))  # something was cut
    with _cpu_kernels():
      (o, lse, _, _), grads = _v4_value_and_grad(q, c, kpe, do, sink, metas)
    for a in (o, lse, *grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(a))))
    o_ref, lse_ref, _ = dsa_sparse.sparse_attention_ref(q, c, kpe, sink, idx, jnp.asarray(valid_kept))
    np.testing.assert_allclose(np.asarray(o, np.float32), np.asarray(o_ref, np.float32), atol=2e-2)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(lse_ref), atol=1e-3)

  def test_zero_dropped_rows_without_block_guarantee(self):
    # tables built without KEEP_EVERY_BLOCK drop whole blocks on overflow; ZERO_DROPPED makes them empty rows
    q, c, kpe, do, sink, idx, valid = _inputs(k=96)
    with mock.patch.object(S4, "KEEP_EVERY_BLOCK", False):
      metas, over, _ = _metas(idx, valid, cap=16, nch=1)
    self.assertTrue(over.any())
    with _cpu_kernels(ZERO_DROPPED=True):
      (o, lse, _, _), grads = _v4_value_and_grad(q, c, kpe, do, sink, metas)
      vis = np.asarray(S4.visited_rows(metas, QB, H, T))[:, 0, 0]
    self.assertGreater(int((~vis).sum()), 0)
    for a in (o, lse, *grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(a))))
    np.testing.assert_array_equal(np.asarray(o)[~vis], 0.0)
    np.testing.assert_array_equal(np.asarray(lse)[~vis], np.broadcast_to(np.asarray(sink), (int((~vis).sum()), H)))

  def test_statistics_carry_no_gradient(self):
    q, c, kpe, _, sink, idx, valid = _inputs()
    metas, _, _ = _metas(idx, valid)
    with _cpu_kernels():
      fn = S4.make_sparse_mla_v4(H, return_lse=True)

      def stats_only(q_, s_):
        _, lse, mx, lns = fn(q_, c, kpe, s_, metas)
        fin = lambda a: jnp.sum(jnp.where(jnp.isfinite(a), a, 0))  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
        return fin(lse) + fin(mx) + fin(lns)

      gq, gs = jax.grad(stats_only, argnums=(0, 1))(q, sink)
    np.testing.assert_array_equal(np.asarray(gq, np.float32), 0.0)
    np.testing.assert_array_equal(gs, 0.0)

  def test_argument_checks_raise_value_error(self):
    with self.assertRaisesRegex(ValueError, "not divisible by the query block"):
      meta_lib.union_core(jnp.zeros((48, 8), jnp.int32), jnp.ones((48, 8), bool), 64, 32, 128)
    with self.assertRaisesRegex(ValueError, "must be <= 32"):
      meta_lib.union_core(jnp.zeros((64, 8), jnp.int32), jnp.ones((64, 8), bool), 64, 64, 128)
    with self.assertRaisesRegex(ValueError, "31-bit"):
      meta_lib.union_core(jnp.zeros((64, 8), jnp.int32), jnp.ones((64, 8), bool), 2**27, 32, 128)

  def test_selection_contract_check(self):
    _, _, _, _, _, idx, valid = _inputs()
    self.assertEqual(S4.selection_errors(idx, valid, S), [])
    ib, vb = np.array(idx), np.array(valid)
    ib[40, 3] = S + 5  # out of range
    vb[50, 2] = False  # valid after invalid
    ib[60, 5] = ib[60, 4]  # duplicate
    self.assertEqual(len(S4.selection_errors(ib, vb, S)), 3)
    with mock.patch.object(S4, "DEBUG_CHECKS", True), mock.patch.object(S4, "BITONIC_META", False):
      bad = np.array(idx)
      bad[70, 1] = bad[70, 0]
      with self.assertRaises(Exception) as ctx:  # the callback's ValueError arrives wrapped by the runtime
        jax.block_until_ready(S4.chunk_metas_fast(jnp.asarray(bad), valid, S, H, num_chunks=NCH, seg=SEG, qb=QB, cap=64))
      self.assertIn("metadata contract", str(ctx.exception))

  def test_scheduling_switches_are_bitwise_neutral(self):
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    with _cpu_kernels():
      base_tree = _v4_value_and_grad(q, c, kpe, do, sink, metas)
      base = _bytes(base_tree)
    variants = {
        "ROW_SPLIT=1": {"flags": {"ROW_SPLIT": 1}},
        "LANE_STATS": {"kw": {"lane_stats": True}},
        "LANE_STATS, ROW_SPLIT=1": {"flags": {"ROW_SPLIT": 1}, "kw": {"lane_stats": True}},
        "INFLIGHT=0": {"flags": {"INFLIGHT": 0}},
        "ZERO_DROPPED on": {"flags": {"ZERO_DROPPED": True}},
        "KEEP_EVERY_BLOCK off": {"flags": {"KEEP_EVERY_BLOCK": False}, "remeta": True},
        "keep_staging": {"kw": {"keep_staging": True}},
        # dKV scatter-add grouping (dsa_scatter_chunks_per_call) and the partial-row gating that bounds it
        "a scatter call per chunk": {"kw": {"scatter_groups": NCH}},
        "a scatter call per chunk, INFLIGHT=1": {"flags": {"INFLIGHT": 1}, "kw": {"scatter_groups": NCH}},
        "one scatter call, INFLIGHT=1": {"flags": {"INFLIGHT": 1}, "kw": {"scatter_groups": 1}},
    }
    for name, v in variants.items():
      with self.subTest(name), _cpu_kernels(**v.get("flags", {})):
        m_v = _metas(idx, valid)[0] if v.get("remeta") else metas
        got = _v4_value_and_grad(q, c, kpe, do, sink, m_v, **v.get("kw", {}))
        if "LANE_STATS" in name:
          # XLA:CPU (interpret mode) rewrites o = acc / l for the (M, 1) statistics into acc * (1 / l), but divides for
          # the lane-replicated (M, 128) ones: a few elements differ by one rounding. Bitwise on TPU (40-step card
          # runs, 67dec5cf0); here: within one bf16 ulp
          for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(base_tree)):
            np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=2**-7, atol=1e-6)
        else:
          self.assertEqual(_bytes(got), base, name)

  def test_backward_gather_ordering_is_bitwise_neutral(self):
    """The backward's gather ordering (INFLIGHT) only orders the gathers: with the chunks in reverse (reverse_bwd) and
    every buffer the kernels allocate NaN-filled, ordered and unordered runs give bitwise the same outputs and
    gradients."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    nan_fill = pltpu.InterpretParams(uninitialized_memory="nan")
    nch = 4
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid, nch=nch)
    self.assertFalse(over.any())
    nan_kernels = {
        "fwd_staged": functools.partial(S4.fwd_staged, interpret=nan_fill),
        "bwd_staged": functools.partial(S4.bwd_staged, interpret=nan_fill),
    }
    names = ("o", "lse", "max", "lse_ns", "dq", "dc", "dk_pe", "dsink")
    # one dKV scatter call per layer, and one per chunk (the partial-dL gate then fires too)
    for groups in (1, nch):
      with _cpu_kernels(INFLIGHT=0, **nan_kernels):
        base_tree = _v4_value_and_grad(q, c, kpe, do, sink, metas, reverse_bwd=True, scatter_groups=groups)
      for leaf in jax.tree.leaves(base_tree):
        self.assertTrue(np.isfinite(np.asarray(leaf, np.float32)).all())
      base = _bytes(base_tree)
      for inflight in (1, 2):
        with self.subTest(inflight=inflight, groups=groups), _cpu_kernels(INFLIGHT=inflight, **nan_kernels):
          got = _v4_value_and_grad(q, c, kpe, do, sink, metas, reverse_bwd=True, scatter_groups=groups)
          for name, a, b in zip(names, _bytes(got), base):  # per output: assertEqual on the raw bytes would diff them
            self.assertTrue(a == b, f"INFLIGHT={inflight}, scatter_groups={groups}: {name} differs")

  def test_gather_slots_are_bitwise_neutral(self):
    """GATHER_SLOTS (dsa_bwd_gather_slots): the backward's staging rotates in place through INFLIGHT fixed buffers
    instead of an explicit ordering dependency. The SparseCore gather stand-in keeps the slot semantics (it writes only
    the rows up to n_valid rounded up to its 2048-row chunk, the rest of the slot keeps what it held, a fresh buffer's
    rest is a fixed fill); with every buffer the kernels allocate NaN-filled, outputs and gradients are bitwise those of
    the run with the explicit dependency, over INFLIGHT, chunk counts and the in-place dKV scatter on / off."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    nan_fill = pltpu.InterpretParams(uninitialized_memory="nan")
    calls = {"slot_gathers": 0}

    def gather(x, idx, n_valid, out=None, chunk=2048, **_):
      n = idx.shape[0]
      if out is not None:
        calls["slot_gathers"] += 1
      base = out if out is not None else jnp.full((n, x.shape[1]), 0x7FC00000, x.dtype)  # rows past n_valid: a fixed fill
      lim = -(-jnp.asarray(n_valid, jnp.int32) // chunk) * chunk
      return jnp.where((jnp.arange(n) < lim)[:, None], jnp.take(x, idx, axis=0), base)

    def scatter_inplace(dls, keyss, rngs, acc, deps=(), **_):
      del rngs, deps
      out = acc
      for dl, keys in zip(dls, keyss):
        ok = keys < acc.shape[0]
        out = out + jax.ops.segment_sum(jnp.where(ok[:, None], dl, 0.0), jnp.where(ok, keys, 0), num_segments=acc.shape[0])
      return out

    names = ("o", "lse", "max", "lse_ns", "dq", "dc", "dk_pe", "dsink")
    q, c, kpe, do, sink, idx, valid = _inputs()
    for nch in (4, 8):
      metas, over, _ = _metas(idx, valid, cap=32 if nch == 8 else 64, nch=nch)
      self.assertFalse(over.any())
      for inflight in (1, 2, 3):
        for inplace in (False, True):
          flags = {
              "INFLIGHT": inflight,
              "sc_gather": gather,
              "fwd_staged": functools.partial(S4.fwd_staged, interpret=nan_fill),
              "bwd_staged": functools.partial(S4.bwd_staged, interpret=nan_fill),
          }
          if inplace:
            flags.update(DET_SCATTER=True, INPLACE_SCATTER=True, sc_scatter_add_det_inplace=scatter_inplace)
          kw = {"reverse_bwd": True, "scatter_groups": nch}
          with _cpu_kernels(GATHER_SLOTS=False, **flags):
            base = _bytes(_v4_value_and_grad(q, c, kpe, do, sink, metas, **kw))
          for fwd in (False, True):  # FWD_GATHER_SLOTS: the forward's staging too
            calls.update(slot_gathers=0)
            with self.subTest(nch=nch, inflight=inflight, inplace=inplace, fwd=fwd), _cpu_kernels(
                GATHER_SLOTS=True, FWD_GATHER_SLOTS=fwd, **flags
            ):
              got = _v4_value_and_grad(q, c, kpe, do, sink, metas, **kw)
              self.assertEqual(calls["slot_gathers"], max(nch - inflight, 0) * (2 if fwd else 1))
              for name, a, b in zip(names, _bytes(got), base):
                self.assertTrue(a == b, f"{name} differs")

  def test_after_returns_idx_and_ties_on_tpu(self):
    """_after returns idx bitwise unchanged; lowered for TPU it is an aliased empty Mosaic call (dsa_after_tie) that
    takes dep as an operand, so the dependency cannot be optimized away."""
    from jax._src import mesh as mesh_lib  # pylint: disable=import-outside-toplevel

    idx = jnp.arange(48, dtype=jnp.int32).reshape(6, 8)
    for dep in (jnp.full((4, 4), jnp.nan, jnp.float32), jnp.ones((3,), jnp.bfloat16)):
      self.assertTrue(np.array_equal(np.asarray(jax.jit(S4._after)(idx, dep)), np.asarray(idx)))  # pylint: disable=protected-access
    tpu = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=mesh_lib.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    )
    dep = jnp.full((4, 4), jnp.nan, jnp.float32)
    with jax.sharding.use_abstract_mesh(tpu):  # TPU lowering on a CPU host: no eager ops inside
      txt = jax.jit(S4._after).trace(idx, dep).lower(lowering_platforms=("tpu",)).as_text()  # pylint: disable=protected-access
    calls = [l for l in txt.splitlines() if "tpu_custom_call" in l]
    self.assertEqual(len(calls), 1, txt)
    self.assertIn("dsa_after_tie", txt)
    self.assertIn("output_operand_aliases", calls[0])


@pytest.mark.cpu_only
class DsaFusedKdCpuTest(unittest.TestCase):
  """KD inside the kernel's forward / backward (kd_chunk) against the separate teacher + student path."""

  def test_fused_kd_matches_separate(self):
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    r = np.random.default_rng(1)
    hi, di = 4, 32
    qi = jnp.asarray(r.standard_normal((T, hi, di)).astype(np.float32))
    wi = jnp.asarray(r.standard_normal((T, hi)).astype(np.float32))
    ki = jnp.asarray(r.standard_normal((S, di)).astype(np.float32))
    nb = T // QB
    take = lambda x_, r_, n_: jnp.take(x_, r_, axis=0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment

    def student(m_):
      return S4.make_kd_student(m_, S, gather=take, scatter=S4._scatter_keys_xla, interpret=True)  # pylint: disable=protected-access

    def kd_chunk(t_i, m_, a, b, k):
      return dsa_sparse.kd_loss_staged_chunk(t_i, m_, a, b, k, student=student(m_))

    lam = 0.37
    with _cpu_kernels():
      fn = S4.make_sparse_mla_v4(H, return_lse=True)
      fk = S4.make_sparse_mla_v4(H, return_lse=True, kd_chunk=kd_chunk)

      def sep(q_, c_, k_, s_, a, b, kk):
        o, _, _, lns = fn(q_, c_, k_, s_, metas)
        x = S4.pack_latent384(c_, k_)
        q_blk = jax.lax.stop_gradient(q_).reshape(nb, QB * H, 576)
        lns_blk = jax.lax.stop_gradient(lns).reshape(nb, QB * H, 1)
        nb_c = nb // NCH
        kl = 0.0
        for i, m in enumerate(metas):
          staged = jnp.take(jax.lax.stop_gradient(x), S4.staged_indices(m, S), axis=0)
          t_i = S4.kd_teacher_staged(q_blk, staged, lns_blk, m, heads=H, blk_off=i * nb_c, interpret=True)
          kl = kl + kd_chunk(t_i, m, a[i * nb_c : (i + 1) * nb_c], b[i * nb_c : (i + 1) * nb_c], kk)[0]
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + lam * kl

      def fused(q_, c_, k_, s_, a, b, kk):
        o, _, _, _, kl, _ = fk(q_, c_, k_, s_, metas, a, b, kk)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + lam * kl

      args = (q, c, kpe, sink, qi.reshape(nb, QB * hi, di), wi.reshape(nb, QB, hi), ki)
      v1, g1 = jax.value_and_grad(sep, argnums=tuple(range(7)))(*args)
      v2, g2 = jax.value_and_grad(fused, argnums=tuple(range(7)))(*args)
    self.assertAlmostEqual(float(v1), float(v2), delta=1e-5 * abs(float(v1)))
    for name, a, b in zip(("q", "c", "k_pe", "sink", "qi", "wi", "ki"), g1, g2):
      a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
      self.assertLess(float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30)), 1e-5, name)

  def test_backward_only_kd_matches_forward_kd(self):
    """kd_bwd_only: no teacher / KL in the forward (KL output 0); the gradients are the forward-KD version's and the
    probe's cotangent is the KL sum the forward would have returned."""
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    r = np.random.default_rng(2)
    hi, di = 4, 32
    nb = T // QB
    take = lambda x_, r_, n_: jnp.take(x_, r_, axis=0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
    qi = jnp.asarray(r.standard_normal((nb, QB * hi, di)).astype(np.float32))
    wi = jnp.asarray(r.standard_normal((nb, QB, hi)).astype(np.float32))
    ki = jnp.asarray(r.standard_normal((S, di)).astype(np.float32))

    def kd_chunk(t_i, m_, a, b, k):
      st = S4.make_kd_student(m_, S, gather=take, scatter=S4._scatter_keys_xla, interpret=True)  # pylint: disable=protected-access
      return dsa_sparse.kd_loss_staged_chunk(t_i, m_, a, b, k, student=st)

    lam = 0.37
    with _cpu_kernels():
      fk = S4.make_sparse_mla_v4(H, return_lse=True, kd_chunk=kd_chunk)
      fb = S4.make_sparse_mla_v4(H, return_lse=True, kd_chunk=kd_chunk, kd_bwd_only=True)

      def fwd_kd(q_, c_, k_, s_, a, b, kk):
        o, _, _, _, kl, _ = fk(q_, c_, k_, s_, metas, a, b, kk)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + lam * kl

      def bwd_kd(q_, c_, k_, s_, a, b, kk, probe):
        o, _, _, _, kl = fb(q_, c_, k_, s_, metas, probe, a, b, kk)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + lam * kl

      args = (q, c, kpe, sink, qi, wi, ki)
      v1, g1 = jax.value_and_grad(fwd_kd, argnums=tuple(range(7)))(*args)
      v2, g2 = jax.value_and_grad(bwd_kd, argnums=tuple(range(8)))(*args, jnp.zeros((), jnp.float32))
    self.assertAlmostEqual(float(v1), float(v2) + lam * float(g2[7]), delta=1e-5 * abs(float(v1)))
    for name, a, b in zip(("q", "c", "k_pe", "sink", "qi", "wi", "ki"), g1, g2[:7]):
      self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)), name)

  def test_kl_in_backward_kernel_matches_xla_kl(self):
    """kd_kl_kernel: the cached-student KL and its logq gradient formed in the backward kernel (teacher from the backward
    kernel) give the same gradients as the XLA KL on that teacher, and the same KL value through the probe."""
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    r = np.random.default_rng(3)
    cap = int(metas[0].num_seg_cap)
    logq = jnp.asarray(-np.abs(r.standard_normal((NCH, cap, QB, SEG))).astype(np.float32) * 3.0)
    logq = logq.at[:, :, 0, 0].set(0.0)  # a tie at logq = 0 (jnp.minimum's balanced gradient)
    rows = jnp.full((NCH,), 7.0, jnp.float32)

    def kd_chunk(t_i, m_, lq_c, r_c):
      return dsa_sparse.kl_from_logq(t_i, m_, lq_c[0]), jax.lax.stop_gradient(r_c[0])

    lam = 0.37
    res = []
    with _cpu_kernels(TEACHER_IN_BWD=True):
      for in_kernel in (False, True):
        fb = S4.make_sparse_mla_v4(
            H, return_lse=True, kd_chunk=kd_chunk, kd_shared=(False, False), kd_bwd_only=True, kd_kl_kernel=in_kernel
        )

        def loss(q_, c_, k_, s_, lq, probe, fb=fb):
          o, _, _, _, kl = fb(q_, c_, k_, s_, metas, probe, lq, rows)
          return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + lam * kl

        res.append(jax.value_and_grad(loss, argnums=tuple(range(6)))(q, c, kpe, sink, logq, jnp.zeros((), jnp.float32)))
    (v1, g1), (v2, g2) = res
    self.assertEqual(float(v1), float(v2))
    self.assertAlmostEqual(float(g1[5]), float(g2[5]), delta=1e-5 * abs(float(g1[5])))
    for name, a, b in zip(("q", "c", "k_pe", "sink", "logq"), g1[:5], g2[:5]):
      a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
      self.assertLess(float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30)), 1e-6, name)


  def test_gather_slots_with_kd_in_backward_kernel(self):
    """GATHER_SLOTS with the KD teacher from the backward kernel (the kernel then also returns the teacher, or the KL
    and its logq gradient, before the passed-back staging): bitwise the gated run's gradients and KL."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    nan_fill = pltpu.InterpretParams(uninitialized_memory="nan")
    nch = 4
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid, nch=nch)
    self.assertFalse(over.any())
    r = np.random.default_rng(3)
    cap = int(metas[0].num_seg_cap)
    logq = jnp.asarray(-np.abs(r.standard_normal((nch, cap, QB, SEG))).astype(np.float32) * 3.0)
    rows = jnp.full((nch,), 7.0, jnp.float32)

    def kd_chunk(t_i, m_, lq_c, r_c):
      return dsa_sparse.kl_from_logq(t_i, m_, lq_c[0]), jax.lax.stop_gradient(r_c[0])

    flags = {
        "TEACHER_IN_BWD": True,
        "INFLIGHT": 2,
        "fwd_staged": functools.partial(S4.fwd_staged, interpret=nan_fill),
        "bwd_staged": functools.partial(S4.bwd_staged, interpret=nan_fill),
    }
    for in_kernel in (False, True):
      res = []
      for slots in (False, True):
        with _cpu_kernels(GATHER_SLOTS=slots, **flags):
          fb = S4.make_sparse_mla_v4(
              H,
              return_lse=True,
              kd_chunk=kd_chunk,
              kd_shared=(False, False),
              kd_bwd_only=True,
              kd_kl_kernel=in_kernel,
              reverse_bwd=True,
              scatter_groups=nch,
          )

          def loss(q_, c_, k_, s_, lq, probe, fb=fb):
            o, _, _, _, kl = fb(q_, c_, k_, s_, metas, probe, lq, rows)
            return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)) + 0.37 * kl

          res.append(_bytes(jax.value_and_grad(loss, argnums=tuple(range(6)))(q, c, kpe, sink, logq, jnp.zeros(()))))
      with self.subTest(kd_kl_kernel=in_kernel):
        self.assertEqual(res[0], res[1])


@pytest.mark.cpu_only
class DsaInplaceScatterFlagsCpuTest(unittest.TestCase):
  """touched_subtiles (in-place dKV scatter): a key sub-tile is skipped only when no block of any input has rows in
  it."""

  def test_flags_match_ranges(self):
    q, c, kpe, do, sink, idx, valid = _inputs()
    del q, c, kpe, do, sink
    metas, _, _ = _metas(idx, valid)
    rngs = [np.asarray(m.x_ranges_fine) for m in metas]
    flags = np.asarray(S4.touched_subtiles([jnp.asarray(r) for r in rngs], 16))
    want = np.zeros(rngs[0].shape[0] - 1, bool)
    for r in rngs:
      for e in range(r.shape[0] - 1):
        want[e] |= bool(np.any(r[e + 1] > r[e]))
    self.assertEqual(flags.shape, (rngs[0].shape[0] - 1, 16))
    np.testing.assert_array_equal(flags[:, 0].astype(bool), want)
    self.assertTrue(np.all(flags == flags[:, :1]))
    # keys past the sequence (padding of S up to whole key tiles) are never touched
    sub = 2048 // 16
    self.assertFalse(flags[-(-S // sub) :, 0].any())

  def test_flags_of_an_empty_chunk_are_zero(self):
    q, c, kpe, do, sink, idx, valid = _inputs(empty_rows=range(T // NCH))  # chunk 0 selects nothing
    del q, c, kpe, do, sink
    metas, _, _ = _metas(idx, valid)
    flags = np.asarray(S4.touched_subtiles([metas[0].x_ranges_fine], 16))
    self.assertFalse(flags.any())


@pytest.mark.tpu_only
class DsaSparseKernelTpuTest(unittest.TestCase):
  """The real kernels (SparseCore gather / scatter-add, compiled TensorCore kernels) on one device per shard."""

  def test_kernel_matches_reference_under_shard_map(self):
    devs = jax.local_devices()  # this host's devices (on a multi-host slice every host runs the test on its own)
    if len(devs) < 8:
      self.skipTest("needs 8 local TPU devices")
    mesh = jax.sharding.Mesh(np.asarray(devs[:8]), ("d",))
    q, c, kpe, do, sink, idx, valid = _inputs()
    metas, over, _ = _metas(idx, valid)
    self.assertFalse(over.any())
    fn = S4.make_sparse_mla_v4(H, return_lse=True)
    rep = jax.sharding.PartitionSpec()

    def per_device(q_, c_, k_, s_, do_):  # every device computes the same layer: checks the kernels compile and agree
      def loss(a, b, e, g):
        o = fn(a, b, e, g, metas)[0]
        return jnp.sum(o.astype(jnp.float32) * do_.astype(jnp.float32)), o

      (_, o), gr = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(q_, c_, k_, s_)
      return o, gr

    o, grads = jax.jit(jax.shard_map(per_device, mesh=mesh, in_specs=(rep,) * 5, out_specs=rep, check_vma=False))(
        q, c, kpe, sink, do
    )

    def ref_loss(a, b, e, g):
      o_ = dsa_sparse.sparse_attention_ref(a, b, e, g, idx, valid)[0]
      return jnp.sum(o_.astype(jnp.float32) * do.astype(jnp.float32)), o_

    (_, o_ref), g_ref = jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3), has_aux=True)(q, c, kpe, sink)
    np.testing.assert_allclose(np.asarray(o, np.float32), np.asarray(o_ref, np.float32), atol=2e-2)
    for a, b in zip(grads, g_ref):
      a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
      self.assertLess(float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-6)), 3e-2)


if __name__ == "__main__":
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  unittest.main()
