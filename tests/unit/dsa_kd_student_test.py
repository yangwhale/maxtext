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

"""CPU tests of the DSA sparse-KD student paths (layers/dsa_sparse.py, kernels/dsa/sparse_mla_sc.py).

The TensorCore kernels run in Pallas interpret mode, the SparseCore gather is jnp.take and the SparseCore scatter-add
an XLA segment-sum. Every variant is checked against the shipped F-layer path (the Pallas student per chunk under
jax.checkpoint, the separate teacher): with f32 indexer kernels to f32 rounding, with the default bf16 MXU operands
within case 04's ruler (1.25x the shipped path's own bf16-vs-f32 L2 difference). Corner cases: rows that see fewer keys
than top-k (the first rows), rows with no key at all, ties (repeated keys, all-zero relu scores), several documents;
plus determinism and, at the attention level, the kernel launch counts (no duplicated KD work).
"""

import collections
import contextlib
import functools
import re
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
S = T
HI, DI = 4, 32
NB = T // QB
NB_C = NB // NCH

CASES = {
    "plain": {},
    "empty_rows": {"empty_rows": (0, 5, 17, 130)},
    "docs": {"docs": 4},
    "ties": {"ties": True},
}


def _take(x, rows, n_valid):
  """SparseCore gather stand-in."""
  del n_valid
  return jnp.take(x, rows, axis=0)


def _selection(seed=0, empty_rows=(), docs=1):
  """Causal top-K selection per row inside the row's document (near keys plus random far ones), ascending, invalid
  entries at the tail; rows in empty_rows select nothing."""
  r = np.random.default_rng(seed)
  idx = np.zeros((T, K), np.int32)
  valid = np.zeros((T, K), bool)
  doc_len = T // docs
  for t in range(T):
    if t in empty_rows:
      continue
    d0 = (t // doc_len) * doc_len
    n = min(K, t - d0 + 1)
    near = np.arange(max(d0, t - n // 2 + 1), t + 1)
    rest = np.setdiff1d(np.arange(d0, t + 1), near)
    far = r.choice(rest, n - len(near), replace=False) if n > len(near) else np.array([], int)
    sel = np.sort(np.concatenate([near, far]))[:n]
    idx[t, : len(sel)] = sel
    valid[t, : len(sel)] = True
  return jnp.asarray(idx), jnp.asarray(valid)


def _metas(idx, valid, cap=64):
  """Union metadata per query chunk (the XLA union, no capacity overflow)."""
  with mock.patch.object(S4, "BITONIC_META", False):
    metas, over, _ = S4.chunk_metas_fast(idx, valid, S, H, num_chunks=NCH, seg=SEG, qb=QB, cap=cap, return_need=True)
  assert not np.asarray(over).any()
  return metas


def _indexer(seed=1, ties=False):
  """Indexer query [T, HI, DI], weights [T, HI], key [S, DI]."""
  r = np.random.default_rng(seed)
  qi = r.standard_normal((T, HI, DI)).astype(np.float32)
  wi = r.standard_normal((T, HI)).astype(np.float32)
  ki = r.standard_normal((S, DI)).astype(np.float32)
  if ties:  # repeated keys (equal scores) and a block of keys orthogonal to every query (all-zero relu scores)
    ki[1::4] = ki[0::4]
    qi[..., :8] = np.abs(qi[..., :8])
    ki[64:96, :8] = -np.abs(ki[64:96, :8])
    ki[64:96, 8:] = 0.0
  return jnp.asarray(qi), jnp.asarray(wi), jnp.asarray(ki)


def _teachers(metas, seed=2):
  """Random teachers in segment layout (positive on member slots, rows summing to 1 over the block's segments)."""
  r = np.random.default_rng(seed)
  out = []
  for m in metas:
    valid, live = dsa_sparse._chunk_valid(m, QB)  # pylint: disable=protected-access
    t = jnp.where(valid, jnp.asarray(r.uniform(0.1, 1.0, valid.shape).astype(np.float32)), 0.0)
    gid = jnp.where(live, m.seg_group, NB_C)
    tot = jax.ops.segment_sum(jnp.sum(t, -1), gid, num_segments=NB_C + 1)
    out.append(t / jnp.maximum(tot[gid][:, :, None], 1e-30))
  return out


def _student_logq(metas, variant, qb_, wb_, ki, *, f32):
  """[(logq, rows)] per chunk for a student variant."""
  if variant == "layer":
    lq_all, r_all = dsa_sparse.make_student_logq_layer(metas, S, gather=_take, interpret=True, f32=f32)(qb_, wb_, ki)
    return [(lq_all[i], r_all[i]) for i in range(len(metas))]
  out = []
  for i, m in enumerate(metas):
    a, b = qb_[i * NB_C : (i + 1) * NB_C], wb_[i * NB_C : (i + 1) * NB_C]
    if variant == "ref":
      student = S4.make_kd_student(m, S, gather=_take, interpret=True, f32=f32)
      out.append(jax.checkpoint(functools.partial(dsa_sparse.student_logq_chunk, m, student=student))(a, b, ki))  # pylint: disable=too-many-function-args
    elif variant == "saved_logq":
      out.append(dsa_sparse.make_student_logq(m, S, NB_C, gather=_take, interpret=True, f32=f32)(a, b, ki))
    else:
      raise ValueError(variant)
  return out


def _value_and_grads(metas, teachers, variant, ins, f32=False):
  """Mean KL against the teachers and its gradients w.r.t. (qi, wi, ki)."""

  def loss(qi, wi, ki):
    lqs = _student_logq(metas, variant, qi.reshape(NB, QB * HI, DI), wi.reshape(NB, QB, HI), ki, f32=f32)
    tot = sum(dsa_sparse.kl_from_logq(teachers[i], m, lqs[i][0]) for i, m in enumerate(metas))
    return tot / jnp.maximum(sum(x[1] for x in lqs), 1.0)

  return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(*ins)


def _rel(a, b):
  """max |a - b| / max |a|."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30))


def _l2(a, b):
  """L2 relative difference of b against a (case 04's measure)."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def _judge(test, grads, names):
  """Case 04's rule on gradients, grads = (truth, shipped, new): the new path (bf16 MXU) against the f32 truth within
  1.25x the ruler (the shipped path's own bf16-vs-f32 L2); exact zeros stay exact."""
  for name, t, r, n in zip(names, *grads):
    t, r, n = (np.asarray(x, np.float32) for x in (t, r, n))
    test.assertTrue(np.all(np.isfinite(n)), name)
    ruler = _l2(t, r)
    test.assertLessEqual(_l2(t, n), 1.25 * ruler + 1e-7, (name, _l2(t, n), ruler))


def _bytes(tree):
  return [np.asarray(x, np.float32).tobytes() for x in jax.tree.leaves(tree)]


@pytest.mark.cpu_only
class DsaKdStudentCpuTest(unittest.TestCase):
  """Student variants against the shipped per-chunk student (interpret mode)."""

  def _check(self, variant, case, *, tol_loss=1e-6, tol_grad=1e-5):
    """One student variant on one corner case: f32 rounding, bf16 ruler, determinism."""
    case = dict(case)
    ties = case.pop("ties", False)
    metas = _metas(*_selection(**case))
    teachers = _teachers(metas)
    ins = _indexer(ties=ties)
    # f32 MXU operands: against the shipped path to f32 rounding
    vt, gt = _value_and_grads(metas, teachers, "ref", ins, f32=True)
    vf, gf = _value_and_grads(metas, teachers, variant, ins, f32=True)
    self.assertLess(abs(float(vf) - float(vt)), tol_loss * abs(float(vt)) + 1e-12)
    for name, a, b in zip(("qi", "wi", "ki"), gt, gf):
      self.assertLess(_rel(a, b), tol_grad, name)
    # bf16 MXU operands (default): within the shipped path's own bf16 ruler
    v0, g0 = _value_and_grads(metas, teachers, "ref", ins)
    v1, g1 = _value_and_grads(metas, teachers, variant, ins)
    self.assertTrue(np.isfinite(float(v1)))
    self.assertLess(abs(float(v1) - float(v0)), tol_loss * abs(float(v0)) + 1e-12)
    _judge(self, (gt, g0, g1), ("qi", "wi", "ki"))
    # determinism: the same inputs twice give the same bits
    v2, g2 = _value_and_grads(metas, teachers, variant, ins)
    self.assertEqual(_bytes((v1, g1)), _bytes((v2, g2)))

  def test_saved_logq(self):
    for name, case in CASES.items():
      with self.subTest(case=name):
        self._check("saved_logq", case)

  def test_layer(self):
    for name, case in CASES.items():
      with self.subTest(case=name):
        self._check("layer", case)


# ------------------------------------------------------------------------------------ whole attention() (F layer)
def _interpret(fn):
  """A kernel wrapper forced into interpret mode (callers pass interpret=False explicitly)."""

  def call(*a, **k):
    return fn(*a, **{**k, "interpret": True})

  return call


def _scatter_xla(dls, keyss, num_keys, *, seg=None, ranges=None, init=None, **_):
  """SparseCore scatter-add stand-in."""
  del seg, ranges
  out = jnp.zeros((num_keys, dls[0].shape[1]), jnp.float32) if init is None else init[:num_keys]
  for dl, keys in zip(dls, keyss):
    ok = keys < num_keys
    out = out + jax.ops.segment_sum(jnp.where(ok[:, None], dl, 0.0), jnp.where(ok, keys, 0), num_segments=num_keys)
  return out


def _sc_gather(x, idx, n_valid, **_):
  del n_valid
  return jnp.take(x, idx, axis=0)


@contextlib.contextmanager
def _cpu_kernels():
  """Every DSA kernel in interpret mode, the SparseCore gather / scatter-add as XLA (as dsa_sparse_kernel_test)."""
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
      "sc_gather": _sc_gather,
      "sc_scatter_add_multi": _scatter_xla,
  }
  with contextlib.ExitStack() as st:
    for name, val in patches.items():
      st.enter_context(mock.patch.object(S4, name, val))
    yield


def _cfg(**kw):
  """The config fields attention() reads."""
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


def _attention_inputs(case, seed=0):
  """Inputs of one F layer (batch 1, one device) plus a shared layer's teacher against the returned student."""
  case = dict(case)
  ties = case.pop("ties", False)
  idx, valid = _selection(seed, **case)
  metas = _metas(idx, valid)
  r = np.random.default_rng(seed + 10)

  def f(*s):
    return jnp.asarray(r.standard_normal(s).astype(np.float32))

  qi, wi, ki = _indexer(seed + 1, ties=ties)
  return types.SimpleNamespace(
      q=(f(1, T, H, 576) * 0.05).astype(jnp.bfloat16),
      c=f(1, 1, S, 512).astype(jnp.bfloat16),
      kpe=f(1, 1, S, 64).astype(jnp.bfloat16),
      do=f(1, T, H, 512).astype(jnp.bfloat16),
      sink=f(H),
      idx=idx[None],
      valid=valid[None],
      m_dev=jax.tree.map(lambda z: z[None, None], metas),
      metas=metas,
      qi=qi[None],
      wi=wi[None],
      ki=ki[None, None],
      t2=_teachers(metas, seed + 3),
  )


def _attention_vg(cfg, x):
  """value_and_grad (not jitted) of: attention output . dO + the layer's KD + a shared layer's KL on the returned
  student, w.r.t. (q, c, k_pe, sink, qi, wi, ki)."""
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
  mi = dsa_sparse.MeshInfo(mesh=mesh, batch_axes=None, ctx_axis=None, cp=1, load_balanced=False, all_axes=("x",))

  def loss(q, c, kpe, sink, qi, wi, ki):  # pylint: disable=too-many-positional-arguments
    outs = dsa_sparse.attention(
        mi, cfg, q, c, kpe, sink, x.idx, x.valid, x.m_dev, kv_full=True, kd=(qi, wi, ki), kd_return_logq=True
    )
    o, kd, lq, rows = outs[0], outs[3], outs[4], outs[5]
    s_kl = sum(dsa_sparse.kl_from_logq(x.t2[i], x.metas[i], lq[0, 0, i]) for i in range(NCH))
    l = jnp.sum(o.astype(jnp.float32) * x.do.astype(jnp.float32)) + kd + 0.3 * s_kl / jnp.maximum(jnp.sum(rows), 1.0)
    return l, (kd, rows)

  return jax.value_and_grad(loss, argnums=tuple(range(7)), has_aux=True)


def _attention_loss(cfg, x):
  return jax.jit(_attention_vg(cfg, x))(x.q, x.c, x.kpe, x.sink, x.qi, x.wi, x.ki)


def _kernel_calls(cfg, x):
  """Pallas kernel launches by name in the traced forward + backward."""
  jaxpr = jax.make_jaxpr(_attention_vg(cfg, x))(x.q, x.c, x.kpe, x.sink, x.qi, x.wi, x.ki)
  return collections.Counter(re.findall(r"name=(dsa_kd_[a-z_]+)", str(jaxpr)))


GRAD_NAMES = ("q", "c", "k_pe", "sink", "qi", "wi", "ki")


@pytest.mark.cpu_only
class DsaKdStudentAttentionCpuTest(unittest.TestCase):
  """attention(kd_return_logq) variants against the shipped F-layer path (separate teacher, checkpointed student)."""

  def _check(self, variant_cfg, case, *, tol_loss=1e-5, tol_grad=1e-5):
    """One attention() configuration on one corner case: f32 rounding, bf16 ruler, determinism, kernel counts."""
    x = _attention_inputs(case)
    with _cpu_kernels():
      (_, (kdt, _)), gt = _attention_loss(_cfg(dsa_indexer_fp32_scores=True), x)
      (_, (kdf, _)), gf = _attention_loss(_cfg(dsa_indexer_fp32_scores=True, **variant_cfg), x)
      (_, (kd0, r0)), g0 = _attention_loss(_cfg(), x)
      (l1, (kd1, r1)), g1 = _attention_loss(_cfg(**variant_cfg), x)
      (l2, _), g2 = _attention_loss(_cfg(**variant_cfg), x)
      calls = _kernel_calls(_cfg(**variant_cfg), x)
    self.assertEqual(float(r0.sum()), float(r1.sum()))
    self.assertTrue(np.isfinite(float(l1)))
    for a, b in ((kdt, kdf), (kd0, kd1)):
      self.assertLess(abs(float(b) - float(a)), tol_loss * abs(float(a)) + 1e-12, (float(a), float(b)))
    for name, a, b in zip(GRAD_NAMES, gt, gf):  # f32 indexer kernels: to f32 rounding
      self.assertLess(_rel(np.asarray(a, np.float32), np.asarray(b, np.float32)), tol_grad, name)
    _judge(self, (gt, g0, g1), GRAD_NAMES)
    self.assertEqual(_bytes((l1, g1)), _bytes((l2, g2)))  # determinism
    # the student's score kernel and its backward once per chunk (no recompute); the teacher once per chunk in the
    # forward (+ once per chunk in the backward when it is recomputed there)
    self.assertEqual(calls["dsa_kd_student_fwd"], NCH, calls)
    self.assertEqual(calls["dsa_kd_student_bwd"], NCH, calls)
    self.assertIn(calls["dsa_kd_teacher_staged"], (NCH, 2 * NCH), calls)

  def test_saved_logq(self):
    for name, case in CASES.items():
      with self.subTest(case=name):
        self._check({"dsa_kd_student_saved_logq": True}, case, tol_loss=1e-6)

  def test_fused_teacher(self):
    for name, case in CASES.items():
      with self.subTest(case=name):
        self._check({"dsa_kd_student_saved_logq": True, "dsa_kd_student_fused_teacher": True}, case)

  def test_sc_scatter(self):
    # the SparseCore scatter-add replaced by its XLA stand-in: checks the staged-key bookkeeping (scatter_rows; pad
    # and dead slots outside every key tile) of the student's key gradient
    for name, case in CASES.items():
      with self.subTest(case=name):
        self._check(
            {"dsa_kd_student_saved_logq": True, "dsa_kd_student_fused_teacher": True, "dsa_kd_student_sc_scatter": True},
            case,
        )


# ---------------------------------------------------------------- KD rows of a shared layer (dsa_kd_rows_from_meta)
def _shared_vg(cfg, x, *, probe_on):
  """value_and_grad (not jitted) f(q, c, k_pe, sink, lq, probe, rows) of a shared layer with the group's cached student
  kd_logq = (lq, rows) (rows None: counted from the layer's own tables), w.r.t. the first six: attention output . dO
  + the layer's KD (forward KD, or with probe_on the backward-only KD whose value is the probe's cotangent)."""
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
  mi = dsa_sparse.MeshInfo(mesh=mesh, batch_axes=None, ctx_axis=None, cp=1, load_balanced=False, all_axes=("x",))

  def loss(q, c, kpe, sink, lq_, probe, rows_):  # pylint: disable=too-many-positional-arguments
    with dsa_sparse.kd_probe(probe if probe_on else None):
      outs = dsa_sparse.attention(mi, cfg, q, c, kpe, sink, x.idx, x.valid, x.m_dev, kv_full=True, kd_logq=(lq_, rows_))
    return jnp.sum(outs[0].astype(jnp.float32) * x.do.astype(jnp.float32)) + outs[3], outs[3]

  # rows is a traced input (as the IndexCache state is), not a compile-time constant XLA could fold into the KD's divide
  return jax.value_and_grad(loss, argnums=tuple(range(6)), has_aux=True)


@pytest.mark.cpu_only
class DsaKdRowsFromMetaCpuTest(unittest.TestCase):
  """dsa_kd_rows_from_meta: a shared layer's KD rows counted from its own segment tables give the same bits as the
  group head's student rows carried in the IndexCache state."""

  def test_meta_rows_equal_student_rows(self):
    for name, case in CASES.items():
      with self.subTest(case=name):
        case = dict(case)
        ties = case.pop("ties", False)
        metas = _metas(*_selection(**case))
        qi, wi, ki = _indexer(ties=ties)
        qb_, wb_ = qi.reshape(NB, QB * HI, DI), wi.reshape(NB, QB, HI)
        with _cpu_kernels():
          for fwd_stats in (True, False):
            with mock.patch.object(dsa_sparse, "KD_STUDENT_FWD_STATS", fwd_stats):
              _, r_layer = dsa_sparse.make_student_logq_layer(metas, S, gather=_take, interpret=True)(qb_, wb_, ki)
            r_meta = jnp.stack([dsa_sparse.meta_rows(m, NB_C, QB) for m in metas])
            self.assertEqual(np.asarray(r_layer).tobytes(), np.asarray(r_meta).tobytes(), (fwd_stats, r_layer, r_meta))

  def _check(self, cfg_kw, probe_on):
    for name, case in CASES.items():
      with self.subTest(case=name, cfg=cfg_kw, probe=probe_on):
        x = _attention_inputs(case)
        cfg = _cfg(dsa_kd_teacher_bwd_only=probe_on, **cfg_kw)
        with _cpu_kernels():
          lq, rows = _attention_inputs_logq(x, cfg_kw)  # the group head's student (logq, rows)
          args = (x.q, x.c, x.kpe, x.sink, lq, jnp.zeros((), jnp.float32))
          carried = jax.jit(_shared_vg(cfg, x, probe_on=probe_on))(*args, rows)
          counted = jax.jit(_shared_vg(cfg, x, probe_on=probe_on))(*args, None)
        self.assertGreater(float(np.asarray(rows).sum()), 0.0)
        self.assertEqual(_bytes(carried), _bytes(counted))
        if probe_on:  # the KD value comes back through the probe: nonzero
          self.assertNotEqual(float(carried[1][5]), 0.0)

  def test_forward_kd(self):
    self._check({"dsa_kd_student_saved_logq": True}, probe_on=False)

  def test_forward_kd_separate_teacher(self):
    self._check({"dsa_kd_fused": False}, probe_on=False)

  def test_backward_only_kd(self):
    self._check({"dsa_kd_student_saved_logq": True, "dsa_kd_student_fused_teacher": True}, probe_on=True)

  def test_backward_only_kd_teacher_in_bwd(self):
    self._check(
        {"dsa_kd_student_saved_logq": True, "dsa_kd_student_fused_teacher": True, "dsa_kd_teacher_in_bwd": True},
        probe_on=True,
    )


def _attention_inputs_logq(x, cfg_kw):
  """The group head's cached student of _attention_inputs: (logq [1, 1, n_chunks, cap, QB, SEG], rows)."""
  qb_ = x.qi[0].reshape(NB, QB * HI, DI)
  wb_ = x.wi[0].reshape(NB, QB, HI)
  f32 = bool(cfg_kw.get("dsa_indexer_fp32_scores", False))
  lq, rows = dsa_sparse.make_student_logq_layer(x.metas, S, gather=_take, interpret=True, f32=f32)(qb_, wb_, x.ki[0, 0])
  return lq[None, None], rows[None, None]


if __name__ == "__main__":
  unittest.main()
