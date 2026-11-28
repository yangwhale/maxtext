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


"""DSA sparse MLA, v4: SparseCore gathers the union rows, TensorCore streams them.

Why: on TensorCore every gathered row costs ~5-6 instruction bundles of scalar work (index load, pad select, tile /
sublane address math; final-bundle dump of the v3 forward: ~11 scalar ops per row, 2 scalar slots per bundle), so a
TC gather can never overlap the matmuls, and per-row DMA (13-16 ns/row) is worse. SparseCore's indirect stream moves
16 rows per descriptor on 2 cores x 16 subcores (measured 422 M rows/s for 1536 B rows incl. the HBM write-back) and
runs asynchronously to the TensorCore. This is the MoE split of labour: SparseCore moves tokens, TensorCore multiplies.

Staging layout: rows in segment order (block-major, SEG slots per segment), [cap_rows, 384] uint32 (the 288 packed
words of meta.pack_latent + 96 zero words: indirect slices must be 128-lane multiples). Pad slots point at scattered
real rows (membership 0) to avoid a hot row.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from maxtext.kernels.dsa import bitonic as _bt
from maxtext.kernels.dsa import meta as meta_lib
from maxtext.kernels.dsa import sparse_mla_tc as tc

W4 = 384


def pack_latent384(c, k_pe):
  """Same words as meta.pack_latent, padded to 384: integer ops in one elementwise fusion (the stack + bitcast form
  made XLA insert column-major copies and stride-2 slices, ~0.5 ms per layer at 32K)."""
  u = lambda x: jax.lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16).astype(jnp.uint32)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  lo = jnp.concatenate([u(c[:, :256]), u(k_pe[:, :32])], axis=1)
  hi = jnp.concatenate([u(c[:, 256:]), u(k_pe[:, 32:])], axis=1)
  return jnp.pad(lo | (hi << 16), ((0, 0), (0, W4 - tc.W)))


def staged_indices(meta: meta_lib.UnionMeta, num_keys: int):
  """[cap * SEG] int32 latent row of every staged slot, segment order (one aligned row-take; ~0.75 ms at 32K)."""
  if meta.x_rows is not None:
    return meta.x_rows
  seg, nb = meta.seg, meta.nb
  nc = meta.ukey.shape[1]
  chunks = meta.ukey.reshape(nb * nc, seg)
  rows = jnp.take(chunks, meta.seg_group * nc + meta.seg_start // seg, axis=0)  # [cap, seg]
  scatter = (jnp.arange(rows.size, dtype=jnp.int32).reshape(rows.shape) * 104729) % num_keys
  return jnp.where((rows >= 0) & (rows < num_keys), rows, scatter).reshape(-1)


def segment_mem(meta: meta_lib.UnionMeta):
  """[cap, 1, SEG] membership bits of every segment (aligned row-take; precomputed in meta.x_mem when present)."""
  if meta.x_mem is not None:
    return meta.x_mem
  nc = meta.ukey.shape[1]
  return jnp.take(meta.umem.reshape(meta.nb * nc, 1, meta.seg), meta.seg_group * nc + meta.seg_start // meta.seg, axis=0)


def precompute(meta: meta_lib.UnionMeta, num_keys: int) -> meta_lib.UnionMeta:
  """Fill the per-segment arrays once per layer group so the layers' forward / backward do no integer gathers."""
  return dataclasses.replace(
      meta,
      x_rows=staged_indices(meta, num_keys),
      x_mem=segment_mem(meta),
      x_keys=scatter_rows(meta, num_keys),
      x_ranges=block_ranges(meta, num_keys),
  )


SC_CORES = int(__import__("os").environ.get("DSA_SC_CORES", 0))  # SparseCores used by the DSA SC kernels (0: all)
COST = None  # (forward, backward) microseconds per capacity segment for the TC kernels' cost estimates (None: none)


def _cores(n):
  """SparseCores the DSA gather / scatter-add kernels use (SC_CORES, if set, leaves the others to e.g. collectives)."""
  return min(n, SC_CORES) if SC_CORES else n


def _cost(us):
  """Scheduling-only estimate of a TC kernel taking `us` microseconds, in the scheduler's units (time = flops / 996
  TFLOP/s per TensorCore)."""
  return pl.CostEstimate(flops=int(us * 1e-6 * 996e12), transcendentals=0, bytes_accessed=0)


GATHER_STREAMS = 1  # sc_gather: independent 16-row indirect gathers in flight per pipeline step (1: original kernel)


def sc_gather(x, idx, n_valid, *, chunk=2048, streams=None, out=None):
  """out[i] = x[idx[i]] for i < n_valid (rounded up to chunk), on all SparseCore subcores; chunks are dealt round
  robin so a dynamic n_valid stays balanced. x [S, 384] u32, idx [cap_rows] int32 (cap_rows % chunk == 0).
  streams (GATHER_STREAMS) > 1: sc_gather_streams.
  out [cap_rows, 384] (GATHER_SLOTS): the rows are written into this buffer in place (aliased); rows past n_valid
  (rounded up to chunk) keep what it held. None: a fresh buffer (rows past n_valid not set)."""
  streams = GATHER_STREAMS if streams is None else streams
  if streams > 1:
    return sc_gather_streams(x, idx, n_valid, chunk=chunk, streams=streams, out=out)
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  n_rows = idx.shape[0]
  w = x.shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes = sc.num_lanes
  nw = _cores(sc.num_cores) * sc.num_subcores
  meta_lib.require(
      n_rows % chunk == 0 and chunk % lanes == 0,
      f"sc_gather: {n_rows} rows must be a multiple of the chunk {chunk}, itself a multiple of {lanes} lanes",
  )
  n_chunks = n_rows // chunk
  mesh = plsc.VectorSubcoreMesh(
      num_cores=_cores(sc.num_cores), num_subcores=sc.num_subcores, core_axis_name="core", subcore_axis_name="subcore"
  )

  def kernel(nv_hbm, idx_hbm, x_hbm, o_hbm, nv_v, idx_v, sem):
    del sem
    wid = jax.lax.axis_index(("core", "subcore"))
    pltpu.sync_copy(nv_hbm, nv_v)
    nv = jnp.minimum(nv_v[pl.ds(0, lanes)][0], n_rows)  # never write past the staging buffer
    my = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

    @pl.loop(0, my)
    def _(k):
      row0 = (k * nw + wid) * chunk
      pltpu.sync_copy(idx_hbm.at[pl.ds(row0, chunk)], idx_v)

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(chunk // lanes,),
          in_specs=pl.BlockSpec((pl.Indirect(lanes), w), lambda i: (idx_v[pl.ds(i * lanes, lanes)], 0)),
          out_specs=(),
          _explicit_indices=True,
      )
      def pipe(step, g_ref):
        (i,) = step.index
        pltpu.sync_copy(g_ref, o_hbm.at[pl.ds(row0 + i * lanes, lanes), :])

      pipe(x_hbm)  # pylint: disable=no-value-for-parameter

  del n_chunks
  return _gather_call(
      kernel,
      x,
      idx,
      n_valid,
      out,
      lanes=lanes,
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(disable_bounds_checks=not DEBUG_CHECKS),
      scratch_types=[pltpu.VMEM((lanes,), jnp.int32), pltpu.VMEM((chunk,), jnp.int32), pltpu.SemaphoreType.DMA((2,))],
  )


def _gather_call(kernel, x, idx, n_valid, out, *, lanes, mesh, compiler_params, scratch_types):
  """Runs a gather kernel(nv, idx, x, o, *scratch): into a fresh output, or into `out` in place (a mutable ref, the
  same aliasing as the in-place dKV scatter: no copy when out has no other use)."""
  n_rows, w = idx.shape[0], x.shape[1]
  nv = jnp.broadcast_to(jnp.asarray(n_valid, jnp.int32), (lanes,))
  if out is None:
    return pl.kernel(  # pylint: disable=too-many-function-args
        kernel,
        out_type=jax.ShapeDtypeStruct((n_rows, w), x.dtype),
        mesh=mesh,
        compiler_params=compiler_params,
        scratch_types=scratch_types,
        name="dsa_sc_gather",
    )(nv, idx, x)
  meta_lib.require(
      out.shape == (n_rows, w) and out.dtype == x.dtype,
      f"sc_gather: slot {out.shape} {out.dtype} for {n_rows} rows of {w} {x.dtype}",
  )
  o_ref = jax.new_ref(out)
  pl.kernel(  # pylint: disable=too-many-function-args
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=compiler_params,
      scratch_types=scratch_types,
      name="dsa_sc_gather_slot",
  )(nv, idx, x, o_ref)
  return jax.freeze(o_ref)


def sc_gather_streams(x, idx, n_valid, *, chunk=2048, streams=4, out=None):
  """sc_gather with `streams` independent pl.Indirect gathers of `lanes` rows each in flight per pipeline step, and
  the gathered rows written back to HBM by asynchronous DMAs straight from the gather buffers (no synchronous copy
  per 16 rows). Indirect row gathers are bound by the read latency of each descriptor, so several in flight raise
  the rows per second; the technique (and the bound of 4 streams: more hang on TPU7x) is the one of tokamax
  ops/csa_gather/pallas_mosaic_tpu_kernel.py (Apache-2.0). A pure copy: the same output as sc_gather."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  n_rows = idx.shape[0]
  w = x.shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes = sc.num_lanes
  nw = _cores(sc.num_cores) * sc.num_subcores
  meta_lib.require(1 < streams <= 4, f"sc_gather_streams: 2..4 streams (more hang on TPU7x), got {streams}")
  meta_lib.require(
      n_rows % chunk == 0 and chunk % (lanes * streams) == 0,
      f"sc_gather_streams: {n_rows} rows must be a multiple of the chunk {chunk}, itself a multiple of"
      f" {lanes} lanes x {streams} streams",
  )
  mesh = plsc.VectorSubcoreMesh(
      num_cores=_cores(sc.num_cores), num_subcores=sc.num_subcores, core_axis_name="core", subcore_axis_name="subcore"
  )
  step_rows = lanes * streams

  def kernel(nv_hbm, idx_hbm, x_hbm, o_hbm, nv_v, idx_v, sem):
    wid = jax.lax.axis_index(("core", "subcore"))
    pltpu.sync_copy(nv_hbm, nv_v)
    nv = jnp.minimum(nv_v[pl.ds(0, lanes)][0], n_rows)  # never write past the staging buffer
    my = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

    @pl.loop(0, my)
    def _(k):
      row0 = (k * nw + wid) * chunk
      pltpu.sync_copy(idx_hbm.at[pl.ds(row0, chunk)], idx_v)

      def body(*g_refs):
        r = pl.program_id(0)
        copies = []
        for s_ in range(streams):
          cp = pltpu.make_async_copy(g_refs[s_], o_hbm.at[pl.ds(row0 + r * step_rows + s_ * lanes, lanes), :], sem.at[s_])
          cp.start()
          copies.append(cp)
        for cp in copies:  # the gather buffers are reused by the pipeline after this step
          cp.wait()

      specs = tuple(
          pl.BlockSpec((pl.Indirect(lanes), w), lambda r, s_=s_: (idx_v[pl.ds(r * step_rows + s_ * lanes, lanes)], 0))
          for s_ in range(streams)
      )
      pltpu.emit_pipeline(body, grid=(chunk // step_rows,), in_specs=specs, out_specs=())(*([x_hbm] * streams))

  return _gather_call(
      kernel,
      x,
      idx,
      n_valid,
      out,
      lanes=lanes,
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
      scratch_types=[
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.SemaphoreType.DMA((streams,)),
      ],
  )


# ------------------------------------------------------------------------------------------------ TC forward on staged rows
MASK_BIAS = True  # membership as a per-query additive 0 / -inf bias broadcast over the H head rows


# Online-softmax guards (NaN safety for a -inf sink and rows without keys): shared with the TensorCore-only kernels,
# see sparse_mla_tc.M_FLOOR.
M_FLOOR = tc.M_FLOOR
_init_ml = tc.init_ml
_finish = tc.finish
_lanes = tc.lanes
_safe_lse = tc.safe_lse


def _mask_bias(bits_row, qb, seg):
  """(1, SEG) membership bits -> (QB, SEG) f32 bias: 0 where query r selected the slot, -inf elsewhere."""
  r = jax.lax.broadcasted_iota(jnp.int32, (qb, seg), 0)
  sel = jnp.bitwise_and(jnp.right_shift(jnp.broadcast_to(bits_row, (qb, seg)), r), 1) == 1
  return jnp.where(sel, 0.0, tc.NEG_INF).astype(jnp.float32)


def _add_bias(z, bias, heads):
  m_rows, seg = z.shape
  qb = m_rows // heads
  return (z.reshape(qb, heads, seg) + bias[:, None, :]).reshape(m_rows, seg)


def _lat_tile(rows_ref):
  """(SEG, 384) u32 staged rows -> (SEG, 576) bf16 [c, k_pe] (lane concats at 256 / 512 are vreg aligned)."""
  c_lo, c_hi, kpe = tc._split3(rows_ref[:, : tc.W])  # pylint: disable=protected-access
  return jnp.concatenate([c_lo, c_hi, kpe], axis=1)


# The absorbed query is either one [.., 576] array or the pair (q_lat [.., 512], q_pe [.., 64]) as the model builds it
# (dsa_q_split): the kernels then read the two pieces and join them in VMEM (a lane concat at 512, vreg aligned), so
# the MXU sees the same (M, 576) operand and the same single QK / dL products, and dQ comes back as the same pair
# (no [.., 576] concatenate before the kernels or split of dQ after them in XLA). Bitwise the same as the one array.
def _is_split(q):
  return isinstance(q, (tuple, list))


def _q_lead(q):
  """The array giving a query's leading shape and dtype (q_lat for a split query)."""
  return q[0] if _is_split(q) else q


def _q_map(fn, q):
  return tuple(fn(x) for x in q) if _is_split(q) else fn(q)


def _q_tile(qc_ref, qpe_ref, qsplit):
  """(M, 576) query tile of the fused kernels: the whole q, or the two pieces joined in VMEM."""
  if qsplit:
    return jnp.concatenate([qc_ref[0], qpe_ref[0]], axis=1)
  return qc_ref[0]


# LSE_NS_OWN_MAX: largest (running max with the sink) - (max logit without it) for which the sum without the sink is
# rescaled from the running sum's exponentials; past it the sum is recomputed under the max logit (one more exp per
# logit, in those blocks only). exp(z - m) underflows below z - m ~ -87, so at a gap of 40 only terms below
# exp(-47) relative to the largest one are lost.
_OWN_MAX_GAP = 40.0


def _l2_own_max(l2_ref, mx_prev, mx_new, m_new, psum, z, seg):
  """l2 = sum exp(z - mx) over the selected keys so far, mx the running max logit without the sink:
  l2 <- l2 exp(mx_prev - mx_new) + sum_j exp(z_j - mx_new), the new terms as psum * exp(m_new - mx_new) (psum =
  sum_j exp(z_j - m_new), m_new >= mx_new the running max with the sink) while m_new - mx_new <= _OWN_MAX_GAP, else
  recomputed. Rows without a selected key so far keep l2 = 0."""
  fin = mx_new > tc.NEG_INF
  mx_s = jnp.where(fin, mx_new, 0.0)
  a2 = jnp.where(mx_prev > tc.NEG_INF, jnp.exp(mx_prev - mx_s), 0.0)
  gap = m_new - mx_s
  big = fin & (gap > _OWN_MAX_GAP)
  f = jnp.where(fin & ~big, jnp.exp(jnp.minimum(gap, _OWN_MAX_GAP)), 0.0)
  l2_ref[...] = a2 * l2_ref[...] + psum * f

  @pl.when(jnp.any(big))
  def _():
    exact = jnp.sum(jnp.exp(z - _lanes(mx_s, seg)), axis=1, keepdims=True)
    l2_ref[...] += jnp.where(big, exact, 0.0)


def _fwd_staged_kernel(
    ns_ref,
    grp_ref,
    rows_ref,
    mem_ref,
    qc_ref,
    qpe_ref,
    sink_ref,
    o_ref,
    lse_ref,
    m_sc,
    l_sc,
    acc,
    *rest,
    seg,
    heads,
    cap,
    fuse=False,
    with_max=False,
    own_max=False,
    qsplit=False,
):
  """with_max: lse_ref is (1, M, 3): [:, 0] lse (with the sink), [:, 1] the row's max logit over its selected keys
  (without the sink; -inf for an empty row), for QK-Clip, [:, 2] the lse over the selected keys without the sink
  (the sparse KD teacher's normalizer; a second running sum, no subtraction). rest = (mx_sc, l2_sc) then.
  own_max (LSE_NS_OWN_MAX): the second sum runs under the max logit without the sink (mx) instead of the running max
  that includes the sink, so a sink far above every selected logit does not underflow it (see _l2_own_max)."""
  mx_sc = rest[0] if with_max else None
  l2_sc = rest[1] if with_max else None

  def write_lse(lse):
    lse = lse[:, :1]
    if with_max:
      l2 = l2_sc[:, :1]
      base = mx_sc[:, :1] if own_max else m_sc[:, :1]
      lse_ns = jnp.where(l2 > 0, base + jnp.log(jnp.where(l2 > 0, l2, 1.0)), tc.NEG_INF)
      lse_ref[0] = jnp.concatenate([lse, mx_sc[:, :1], lse_ns], axis=1)
    else:
      lse_ref[0] = lse

  s = pl.program_id(0)
  ns = ns_ref[0]
  b = grp_ref[s]
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != b)
  last = jnp.logical_or(s == ns - 1, grp_ref[jnp.minimum(s + 1, cap - 1)] != b)
  m_rows = qc_ref.shape[1]

  @pl.when(first)
  def _():
    m0, l0 = _init_ml(sink_ref[...])
    m_sc[...], l_sc[...] = jnp.broadcast_to(m0, m_sc.shape), jnp.broadcast_to(l0, l_sc.shape)
    acc[...] = jnp.zeros_like(acc)
    if with_max:
      mx_sc[...] = jnp.full(mx_sc.shape, tc.NEG_INF, jnp.float32)
      l2_sc[...] = jnp.zeros_like(l2_sc)

  if fuse and SUBT > 1:
    meta_lib.require(
        not with_max, "with_max: not implemented for the sub-tiled forward"
    )  # sub-tiles in one basic block: QK of tile j+1 can overlap the softmax of tile j
    sub = seg // SUBT
    q = _q_tile(qc_ref, qpe_ref, qsplit)
    m_c, l_c = m_sc[...], l_sc[...]
    a_c = acc[...]
    bits_all = mem_ref[...]
    for j in range(SUBT):
      lat = _lat_tile(rows_ref.at[pl.ds(j * sub, sub), :])
      z = tc._nt(q, lat)  # pylint: disable=protected-access
      z = _add_bias(z, _mask_bias(bits_all[:, j * sub : (j + 1) * sub], m_rows // heads, sub), heads)
      m_new = jnp.maximum(m_c, jnp.max(z, axis=1, keepdims=True))
      alpha = jnp.exp(m_c - m_new)
      p = jnp.exp(z - m_new)
      l_c = alpha * l_c + jnp.sum(p, axis=1, keepdims=True)
      a_c = alpha * a_c + tc._nn(p.astype(tc._mm()), lat[:, : 2 * tc.DV_HALF])  # pylint: disable=protected-access
      m_c = m_new
    m_sc[...] = m_c
    l_sc[...] = l_c
    acc[...] = a_c

    @pl.when(last)
    def _():
      o, lse = _finish(acc[...], l_sc[...], m_sc[...])
      o_ref[0] = o.astype(o_ref.dtype)
      lse_ref[0] = lse[:, :1]

    return
  if fuse and ROW_SPLIT > 1:  # independent row groups (whole queries): their matmul / softmax chains can interleave
    lat = _lat_tile(rows_ref)
    q = _q_tile(qc_ref, qpe_ref, qsplit)
    bits = mem_ref[...]
    rg = m_rows // ROW_SPLIT
    qg = rg // heads
    zs = [tc._nt(q[i * rg : (i + 1) * rg], lat) for i in range(ROW_SPLIT)]  # pylint: disable=protected-access
    full_bias = _mask_bias(bits, m_rows // heads, seg)
    for i in range(ROW_SPLIT):
      z = _add_bias(zs[i], full_bias[i * qg : (i + 1) * qg], heads)
      m_prev = m_sc[i * rg : (i + 1) * rg]
      zmax = jnp.max(z, axis=1, keepdims=True)
      mx_prev = mx_sc[i * rg : (i + 1) * rg] if with_max else None
      if with_max:
        mx_sc[i * rg : (i + 1) * rg] = jnp.maximum(mx_prev, zmax)
      m_new = jnp.maximum(m_prev, zmax)
      alpha = jnp.exp(m_prev - m_new)
      p = jnp.exp(z - _lanes(m_new, seg))
      psum = jnp.sum(p, axis=1, keepdims=True)
      l_sc[i * rg : (i + 1) * rg] = alpha * l_sc[i * rg : (i + 1) * rg] + psum
      if with_max and own_max:
        _l2_own_max(l2_sc.at[i * rg : (i + 1) * rg], mx_prev, jnp.maximum(mx_prev, zmax), m_new, psum, z, seg)
      elif with_max:
        l2_sc[i * rg : (i + 1) * rg] = alpha * l2_sc[i * rg : (i + 1) * rg] + psum
      pv = tc._nn(p.astype(tc._mm()), lat[:, : 2 * tc.DV_HALF])  # pylint: disable=protected-access
      acc[i * rg : (i + 1) * rg] = _lanes(alpha, 2 * tc.DV_HALF) * acc[i * rg : (i + 1) * rg] + pv
      m_sc[i * rg : (i + 1) * rg] = m_new

    @pl.when(last)
    def _():
      o, lse = _finish(acc[...], l_sc[...], m_sc[...])
      o_ref[0] = o.astype(o_ref.dtype)
      write_lse(lse)

    return
  if fuse:  # one (SEG, 576) operand: QK and PV are single matmuls accumulated in the MXU
    lat = _lat_tile(rows_ref)
    z = tc._nt(_q_tile(qc_ref, qpe_ref, qsplit), lat)  # pylint: disable=protected-access
  else:
    c_lo, c_hi, kpe = tc._split3(rows_ref[:, : tc.W])  # pylint: disable=protected-access
    qc = qc_ref[0]
    z = tc._nt(qc[:, : tc.DV_HALF], c_lo) + tc._nt(qc[:, tc.DV_HALF :], c_hi) + tc._nt(qpe_ref[0], kpe)  # pylint: disable=protected-access
  if MASK_BIAS:
    z = _add_bias(z, _mask_bias(mem_ref[...], m_rows // heads, seg), heads)
  else:
    z = jnp.where(tc._member_mask(mem_ref[...], m_rows, seg, heads), z, tc.NEG_INF)  # pylint: disable=protected-access
  m_prev = m_sc[...]
  zmax = jnp.max(z, axis=1, keepdims=True)
  mx_prev = mx_sc[...] if with_max else None
  if with_max:
    mx_sc[...] = jnp.maximum(mx_prev, zmax)
  m_new = jnp.maximum(m_prev, zmax)
  alpha = jnp.exp(m_prev - m_new)
  p = jnp.exp(z - _lanes(m_new, seg))
  psum = jnp.sum(p, axis=1, keepdims=True)
  l_sc[...] = alpha * l_sc[...] + psum
  if with_max and own_max:
    _l2_own_max(l2_sc, mx_prev, jnp.maximum(mx_prev, zmax), m_new, psum, z, seg)
  elif with_max:
    l2_sc[...] = alpha * l2_sc[...] + psum
  pb = p.astype(tc._mm())  # pylint: disable=protected-access
  if fuse:
    acc[...] = _lanes(alpha, 2 * tc.DV_HALF) * acc[...] + tc._nn(pb, lat[:, : 2 * tc.DV_HALF])  # pylint: disable=protected-access
  else:
    a_h = _lanes(alpha, tc.DV_HALF)
    acc[:, : tc.DV_HALF] = a_h * acc[:, : tc.DV_HALF] + tc._nn(pb, c_lo)  # pylint: disable=protected-access
    acc[:, tc.DV_HALF :] = a_h * acc[:, tc.DV_HALF :] + tc._nn(pb, c_hi)  # pylint: disable=protected-access
  m_sc[...] = m_new

  @pl.when(last)
  def _():
    o, lse = _finish(acc[...], l_sc[...], m_sc[...])
    o_ref[0] = o.astype(o_ref.dtype)
    write_lse(lse)


LANE_STATS = False  # forward running max / sums lane-replicated (M, 128) instead of (M, 1); bitwise the same
ROW_SPLIT = int(
    __import__("os").environ.get("DSA_ROW_SPLIT", 2)
)  # forward: 2 independent row groups (bitwise same, ~5% faster)
FUSE = True  # default: fused (SEG, 576) operand (see fwd / bwd staged kernels)
# kernel-side KD (make_sparse_mla_v4 kd_chunk): the backward's teacher comes out of the backward kernel itself (its
# probabilities times exp(lse - lse_ns)) instead of a separate teacher pass over the re-gathered rows; not bitwise
# (last-bit rounding of the teacher used for the KL gradient; the forward's teacher and loss are unchanged)
TEACHER_IN_BWD = False
_KD_EPS = 1e-8  # dsa_sparse.KD_EPS (the KL inside the backward kernel, kd_kl_kernel)
_LOG_KD_EPS = float(np.log(1e-8))
# The forward's lse without the sink (the sparse KD teacher's normalizer) summed under the max logit without the sink
# instead of the running max with it: exact when a sink exceeds every selected logit of a row by more than ~87 (the
# default sum underflows there: the teacher loses its normalization, or the row's teacher becomes 0). Rounding of
# the teacher differs in the last bits, so it is a switch (dsa_kd_lse_ns_own_max).
LSE_NS_OWN_MAX = False


def fuse_bwd_ok():
  return FUSE and SUBT_BWD > 1


SUBT = 1  # sub-tiles per segment inside the staged forward kernel (fused path); 1 is fastest (measured)
SUBT_BWD = 2  # sub-tiles in the staged backward kernel (2: -3% measured)
STAGE_BUFFERS = 2  # pipeline depth of the staged-row blocks in the TensorCore kernels


# Scalar-prefetched operands of the staged kernels: num_seg [1] and seg_group [cap] (the segment table's start / count /
# part are not read: a segment's rows, membership and output block come from its grid position and its group). The
# kernels' ref positions below count these.
_NPF = 2


def _seg_scalars(meta: meta_lib.UnionMeta):
  """The staged kernels' scalar-prefetch operands: (num_seg [1], seg_group [cap])."""
  return meta.num_seg.reshape(1), meta.seg_group


def _stage_spec(seg):
  idx = lambda s, ns, g: (s, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  if STAGE_BUFFERS == 2:
    return pl.BlockSpec((seg, W4), idx)
  return pl.BlockSpec((seg, W4), idx, pipeline_mode=pl.Buffered(STAGE_BUFFERS))


def _with_extra_inputs(gs, n):
  """Same grid spec plus n untouched inputs left in HBM (the aliased whole-layer output buffers)."""
  return pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=gs.num_scalar_prefetch,
      grid=gs.grid,
      in_specs=list(gs.in_specs) + [pl.BlockSpec(memory_space=pl.ANY)] * n,
      out_specs=gs.out_specs,
      scratch_shapes=gs.scratch_shapes,
  )


def fwd_staged(
    q_abs,
    staged,
    sink,
    meta: meta_lib.UnionMeta,
    *,
    heads,
    out_f32=False,
    interpret=False,
    fuse=None,
    blk_off=0,
    prev=None,
    with_max=False,
    blocked=False,
    lanes=None,
    pass_staged=False,
):
  """TC forward over SparseCore-staged rows [cap * SEG, 384] u32 (segment order). Same outputs as sparse_mla_fwd_v2.
  FWD_GATHER_SLOTS: pass_staged (blocked only) also returns `staged` itself, last, as an output aliased to the input
  (unchanged, nothing written), so the buffer's next writer (a later chunk's in-place gather) depends on this call.
  With prev=(o, lse) (full-layer buffers from the previous chunk), q_abs is the whole layer's q, this chunk's blocks
  start at blk_off, and the outputs are written in place into prev (no per-chunk slices or concatenation).
  blocked: q_abs, prev and the outputs are in the kernel's block shape [T / QB, QB * H, ...] (the caller reshapes
  once per layer; reshaping the whole-layer buffers around every chunk's call costs a relayout copy each time).
  q_abs may be the pair (q_lat, q_pe) (see _q_tile)."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  split = _is_split(q_abs)
  q0 = _q_lead(q_abs)
  if blocked:
    nb, m_rows, _ = q0.shape
    h = m_rows // qb
    t = nb * qb
    q = q_abs
  else:
    t, h, _ = q0.shape
    nb, m_rows = t // qb, qb * h
    q = _q_map(lambda x: x.reshape(nb, m_rows, x.shape[-1]), q_abs)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q0.dtype
  fuse = FUSE if fuse is None else fuse
  nl = 3 if with_max else 1  # lse lanes: [lse, max logit without the sink, lse without the sink]
  # running max / sums: (M, 1), or lane-replicated (M, 128) as splash keeps them (LANE_STATS)
  sl = 128 if (LANE_STATS if lanes is None else lanes) and fuse and SUBT == 1 else 1
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  mem = segment_mem(meta)  # [cap, 1, seg]
  if split:
    qa, qb_ = q
  else:
    qa, qb_ = (q, jnp.zeros((1, 8, 128), q.dtype)) if fuse else (q[..., :512], q[..., 512:])
  whole = fuse and not split  # one (M, 576) query block (and an unread dummy for q_pe)
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=[
          _stage_spec(seg),
          pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
          pl.BlockSpec((1, m_rows, 576 if whole else 512), blk),
          pl.BlockSpec((1, 8, 128), lambda *_: (0, 0, 0)) if whole else pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * tc.DV_HALF), blk), pl.BlockSpec((1, m_rows, nl), blk)],
      scratch_shapes=[
          pltpu.VMEM((m_rows, sl), jnp.float32),
          pltpu.VMEM((m_rows, sl), jnp.float32),
          pltpu.VMEM((m_rows, 2 * tc.DV_HALF), jnp.float32),
      ]
      + ([pltpu.VMEM((m_rows, sl), jnp.float32)] * 2 if with_max else []),
  )
  kern = functools.partial(
      _fwd_staged_kernel,
      seg=seg,
      heads=h,
      cap=cap,
      fuse=fuse,
      with_max=with_max,
      own_max=LSE_NS_OWN_MAX,
      qsplit=split and fuse,
  )
  extra, aliases = (), {}
  if prev is not None:  # two untouched aliased inputs after the 5 inputs: outputs 0 / 1 are written in place
    grid_spec = _with_extra_inputs(grid_spec, 2)
    extra = prev if blocked else (prev[0].reshape(nb, m_rows, 2 * tc.DV_HALF), prev[1].reshape(nb, m_rows, nl))
    n_in = _NPF + 5
    aliases = {n_in: 0, n_in + 1: 1}
    kern0 = kern
    kern = lambda *refs: kern0(*refs[:n_in], *refs[n_in + 2 :])  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  out_shape = [
      jax.ShapeDtypeStruct((nb, m_rows, 2 * tc.DV_HALF), out_dtype),
      jax.ShapeDtypeStruct((nb, m_rows, nl), jnp.float32),
  ]
  if pass_staged:  # staged (operand _NPF) back out unchanged as a third output in HBM, never touched by the kernel
    meta_lib.require(blocked, "fwd_staged: pass_staged needs the blocked layout")
    n_ops = _NPF + 5 + len(extra)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=grid_spec.num_scalar_prefetch,
        grid=grid_spec.grid,
        in_specs=grid_spec.in_specs,
        out_specs=list(grid_spec.out_specs) + [pl.BlockSpec(memory_space=pl.ANY)],
        scratch_shapes=grid_spec.scratch_shapes,
    )
    aliases = dict(aliases)
    aliases[_NPF] = 2
    out_shape.append(jax.ShapeDtypeStruct(staged.shape, staged.dtype))
    kern1 = kern
    kern = lambda *refs: kern1(*refs[: n_ops + 2], *refs[n_ops + 3 :])  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_sparse_mla_fwd_staged",
      input_output_aliases=aliases,
      cost_estimate=_cost(COST[0] * cap) if COST else None,
  )(
      *_seg_scalars(meta), staged, mem, qa, qb_, sink_rows, *extra
  )  # pylint: disable=protected-access
  o, lse = outs[0], outs[1]
  if pass_staged:
    return o, lse, outs[2]
  if blocked:
    return o, lse
  if with_max:
    return o.reshape(t, h, 2 * tc.DV_HALF), lse.reshape(t, h, nl)
  return o.reshape(t, h, 2 * tc.DV_HALF), lse.reshape(t, h)


# ------------------------------------------------------------------------------------------------ sparse KD teacher
def _kd_teacher_kernel(ns_ref, grp_ref, rows_ref, mem_ref, qc_ref, *refs, seg, heads, qsplit=False):
  """One segment: teacher[q, slot] = (1 / H) sum_h exp(z_h(q, slot) - lse_ns_h(q)) where q selected the slot, else 0
  (lse_ns: the forward's lse over the selected keys without the sink). refs = ([qpe_ref with qsplit], lns_ref,
  t_ref)."""
  del ns_ref, grp_ref
  qpe_ref, lns_ref, t_ref = refs if qsplit else (None,) + tuple(refs)
  m_rows = qc_ref.shape[1]
  qb = m_rows // heads
  z = tc._nt(_q_tile(qc_ref, qpe_ref, qsplit), _lat_tile(rows_ref))  # pylint: disable=protected-access
  z = _add_bias(z, _mask_bias(mem_ref[...], qb, seg), heads)
  lns = lns_ref[0][:, -1:]  # (M, 1): the last lane (the forward's [lse, max, lse_ns] lanes can come in whole)
  # a row that selected nothing (lse_ns = -inf) gets +inf here, so exp(z - inf) = 0 on the whole row: the same zeros as
  # selecting on every element, with one select per row instead of two per element
  lns = jnp.where(lns > tc.NEG_INF, lns, jnp.inf)
  p = jnp.exp(z - lns)
  t_ref[0] = jnp.sum(p.reshape(qb, heads, seg), axis=1) * (1.0 / (heads + 1e-8))  # calculate_indexer_loss: / (H + EPS)


def kd_teacher_staged(q_blk, staged, lns_blk, meta: meta_lib.UnionMeta, *, heads, blk_off=0, interpret=False):
  """Sparse KD teacher of one query chunk in segment layout: [cap, QB, SEG] f32, teacher[s, q, j] for the query q of
  segment s's block and its staged slot j (0 where q did not select the slot; segments past num_seg are not written).

  q_blk [T / QB, QB * H, 576] (the whole layer, block shape), staged [cap * SEG, 384] u32 (this chunk's staged rows,
  as for the forward), lns_blk [T / QB, QB * H, 1] (lse over the selected keys without the sink). One QK pass per
  segment, no PV; forward only (the teacher takes no gradient). The layers of an IndexCache group share the segment
  layout, so their teachers add slot by slot (the group-average teacher). q_blk may be the pair (q_lat, q_pe)."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  split = _is_split(q_blk)
  nb, m_rows, _ = _q_lead(q_blk).shape
  nl = lns_blk.shape[-1]  # 1, or the forward's 3 statistics lanes with lse_ns last (read in the kernel: no XLA slice)
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  # lns_blk is the whole layer's blocks, or only this chunk's (block ids relative to the chunk): the forward passes the
  # chunk's rows of its in-place statistics buffer, so the next chunk's in-place update does not force a copy of all
  meta_lib.require(
      lns_blk.shape[0] in (nb, meta.nb),
      f"kd_teacher_staged: statistics for {lns_blk.shape[0]} blocks: expected the layer's {nb} or the"
      f" chunk's {meta.nb}",
  )
  lblk = blk if lns_blk.shape[0] == nb else (lambda s, ns, g: (g[s], 0, 0))  # noqa: E731
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=[
          _stage_spec(seg),
          pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
      ]
      + [pl.BlockSpec((1, m_rows, x.shape[-1]), blk) for x in (q_blk if split else (q_blk,))]
      + [pl.BlockSpec((1, m_rows, nl), lblk)],
      out_specs=pl.BlockSpec((1, qb, seg), lambda s, ns, g: (s, 0, 0)),
  )
  return pl.pallas_call(
      functools.partial(_kd_teacher_kernel, seg=seg, heads=heads, qsplit=split),
      grid_spec=grid_spec,
      out_shape=jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32),
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_kd_teacher_staged",
      cost_estimate=_cost(COST[0] * 0.55 * cap) if COST else None,
  )(
      *_seg_scalars(meta), staged, segment_mem(meta), *(q_blk if split else (q_blk,)), lns_blk
  )  # pylint: disable=protected-access


def kd_teachers(q_abs, c, k_pe, lns, metas, *, heads, consume=None):
  """Teachers of every query chunk of a layer (kd_teacher_staged): re-gathers each chunk's staged rows on SparseCore
  (as the forward did) and runs the teacher kernel. Without consume: [n_chunks, cap, QB, SEG] f32. With
  consume(i, teacher_i) -> array: the chunk's teacher goes straight to it and the next chunk's gather waits for its
  result, so one chunk's teacher is alive at a time; returns the list of consume results."""
  x = pack_latent384(c, k_pe)
  s_keys = x.shape[0]
  t, h, _ = _q_lead(q_abs).shape
  qb0 = metas[0].qb
  q_blk = _q_map(lambda y: y.reshape(t // qb0, qb0 * h, y.shape[-1]), q_abs)
  lns_blk = lns.reshape(t // qb0, qb0 * h, 1).astype(jnp.float32)
  tcn = t // len(metas)
  outs, deps = [], []
  for i, m in enumerate(metas):
    gidx = staged_indices(m, s_keys)
    if consume is not None and deps:
      gidx = _after(gidx, deps[-1])
    elif consume is None and INFLIGHT and i >= INFLIGHT:
      gidx = _after(gidx, outs[i - INFLIGHT])
    staged = sc_gather(x, gidx, m.num_seg * m.seg)
    teacher = kd_teacher_staged(q_blk, staged, lns_blk, m, heads=heads, blk_off=i * (tcn // m.qb))
    if consume is None:
      outs.append(teacher)
    else:
      r = consume(i, teacher)
      outs.append(r)
      deps.append(jax.lax.stop_gradient(jnp.asarray(r[0] if isinstance(r, tuple) else r, jnp.float32).reshape(-1)))
  return jnp.stack(outs) if consume is None else outs


# ------------------------------------------------------------------------------------------------ sparse KD student
KW = 128  # packed u32 words per indexer-key row for the SparseCore gather (D / 2 used: bf16 pairs; padded)


def pack_key128(k):
  """[S, D] indexer key (D <= 256, even) -> [S, KW] u32 (bf16 pairs: low half = columns 0..D/2-1, high = the rest)."""
  h = k.shape[1] // 2
  u = lambda x: jax.lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16).astype(jnp.uint32)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  w = u(k[:, :h]) | (u(k[:, h:]) << 16)
  return jnp.pad(w, ((0, 0), (0, KW - h)))


def _key_tile(rows_ref, d):
  lo, hi = tc._unpack(rows_ref[:, : d // 2])  # pylint: disable=protected-access
  return jnp.concatenate([lo, hi], axis=1)  # (SEG, D) bf16


def _mm_dot(a, b, dims, f32):
  """MXU product with f32 accumulation; f32: float32 operands at HIGHEST precision (fp32 indexer scores)."""
  if f32:
    return jax.lax.dot_general(
        a.astype(jnp.float32),
        b.astype(jnp.float32),
        dims,
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
    )
  return jax.lax.dot_general(a.astype(tc._mm()), b.astype(tc._mm()), dims, preferred_element_type=jnp.float32)  # pylint: disable=protected-access


def _student_scores(qi, kt, w, qb, f32=False):
  """qi (QB * J, D) bf16, kt (SEG, D) bf16, w (QB, J) f32 -> relu(qi . kt) (QB * J, SEG) f32 and the score
  sum_j w[q, j] relu(qi[q, j] . kt) (QB, SEG)."""
  a = jax.nn.relu(_mm_dot(qi, kt, (((1,), (1,)), ((), ())), f32))
  j = qi.shape[0] // qb
  return a, jnp.sum(a.reshape(qb, j, a.shape[1]) * w[:, :, None], axis=1)


def _kd_student_fwd_kernel(ns_ref, grp_ref, kst_ref, qi_ref, w_ref, s_ref, *, qb, f32=False):
  del ns_ref, grp_ref
  qi = qi_ref[0]
  _, sc = _student_scores(qi, _key_tile(kst_ref, qi.shape[1]), w_ref[0], qb, f32)
  s_ref[0] = sc


KD_STUDENT_DK_T = False  # dsa_kd_student_dk_transpose: the student backward's dk as the transpose of qi^T . da


def _kd_student_bwd_kernel(ns_ref, grp_ref, kst_ref, qi_ref, w_ref, ds_ref, *rest, qb, cap, f32=False, from_logq=False):
  """dqi / dw accumulate over a block's (consecutive) segments in their resident output blocks; dk per segment.
  from_logq: ds_ref is the logq cotangent g and rest starts with (logq, gsum, membership bits): the log-softmax
  gradient ds = g - exp(logq) * gsum on the selected slots (0 elsewhere) is formed here, in VMEM."""
  if from_logq:
    lq_ref, gsum_ref, mem_ref, dqi0, dw0, dqi_ref, dw_ref, dk_ref = rest
  else:
    dqi0, dw0, dqi_ref, dw_ref, dk_ref = rest
  del dqi0, dw0
  s = pl.program_id(0)
  b = grp_ref[s]
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != b)
  del ns_ref, cap
  qi = qi_ref[0]
  kt = _key_tile(kst_ref, qi.shape[1])
  w = w_ref[0]
  # only the head scores: the weighted head sum of _student_scores is not needed here (and would cost a multiply and
  # a reduction over the whole (QB * J, SEG) tile if the kernel's jaxpr kept it)
  a = jax.nn.relu(_mm_dot(qi, kt, (((1,), (1,)), ((), ())), f32))
  if from_logq:
    seg = ds_ref.shape[2]
    r = jax.lax.broadcasted_iota(jnp.int32, (qb, seg), 0)
    sel = jnp.bitwise_and(jnp.right_shift(jnp.broadcast_to(mem_ref[0], (qb, seg)), r), 1) == 1
    g = jnp.where(sel, ds_ref[0], 0.0)
    q = jnp.exp(jnp.where(sel, lq_ref[0], -jnp.inf))
    ds = jnp.where(sel, g - q * gsum_ref[0], 0.0)  # (QB, SEG); gsum (QB, 1)
  else:
    ds = ds_ref[0]  # (QB, SEG)
  j = qi.shape[0] // qb
  da = jnp.where(a > 0, (w[:, :, None] * ds[:, None, :]).reshape(qb * j, ds.shape[1]), 0.0)
  dqi = _mm_dot(da, kt, (((1,), (0,)), ((), ())), f32)  # (QB * J, D)
  dw = jnp.sum(a.reshape(qb, j, a.shape[1]) * ds[:, None, :], axis=2)  # (QB, J)

  @pl.when(first)
  def _():
    dqi_ref[0] = jnp.zeros_like(dqi_ref[0])
    dw_ref[0] = jnp.zeros_like(dw_ref[0])

  dqi_ref[0] += dqi
  dw_ref[0] += dw
  if KD_STUDENT_DK_T:
    # dk^T = qi^T . da, transposed once at the end: the (D, SEG) result is a small transpose, where da^T . qi
    # transposes the whole (QB * J, SEG) da (LLO, 32K chunk shape: 5039 -> 4089 bundles per segment)
    dk_ref[...] = _mm_dot(qi, da, (((0,), (0,)), ((), ())), f32).T
  else:
    dk_ref[...] = _mm_dot(da, qi, (((0,), (0,)), ((), ())), f32)  # (SEG, D)


def _student_specs(meta, qbj, d, qb, j, seg):
  blk = lambda s, ns, g: (g[s], 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  seg3 = lambda s, ns, g: (s, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  return (
      blk,
      seg3,
      [
          pl.BlockSpec((seg, KW), lambda s, ns, g: (s, 0)),
          pl.BlockSpec((1, qbj, d), blk),
          pl.BlockSpec((1, qb, j), blk),
      ],
  )


def kd_student_fwd(qi_blk, w_blk, kst, meta: meta_lib.UnionMeta, *, interpret=False, f32=False):
  """Student scores of one chunk in segment layout [cap, QB, SEG] f32 (segments past num_seg not written).
  qi_blk [NB_c, QB * J, D] bf16, w_blk [NB_c, QB, J] f32 (this chunk's blocks), kst [cap * SEG, KW] u32 (the chunk's
  staged indexer-key rows, pack_key128 then the SparseCore gather)."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  _, qbj, d = qi_blk.shape
  j = qbj // qb
  _, seg3, ins = _student_specs(meta, qbj, d, qb, j, seg)
  gs = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF, grid=(meta.num_seg,), in_specs=ins, out_specs=pl.BlockSpec((1, qb, seg), seg3)
  )
  return pl.pallas_call(
      functools.partial(_kd_student_fwd_kernel, qb=qb, f32=f32),
      grid_spec=gs,
      out_shape=jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32),
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_kd_student_fwd",
  )(
      *_seg_scalars(meta), kst, qi_blk, w_blk
  )  # pylint: disable=protected-access


def _seg_member(bits_row, qb, seg):
  """(1, SEG) membership bits -> (QB, SEG) bool: query r of the block selected the slot."""
  r = jax.lax.broadcasted_iota(jnp.int32, (qb, seg), 0)
  return jnp.bitwise_and(jnp.right_shift(jnp.broadcast_to(bits_row, (qb, seg)), r), 1) == 1


STUDENT_NEG = -1e30  # floor of the student's per-query running max (as dsa_sparse._logq_from_scores)


def _kd_student_fwd_stats_kernel(
    ns_ref, grp_ref, kst_ref, qi_ref, w_ref, mem_ref, m0, l0, s_ref, m_ref, l_ref, *, qb, f32=False
):
  """Scores of one segment plus each query's running max / sum of exp over its selected slots in its block's
  segments so far (the block's segments are consecutive grid steps; m / l stay resident per block)."""
  del ns_ref, m0, l0
  s = pl.program_id(0)
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != grp_ref[s])
  qi = qi_ref[0]
  _, sc = _student_scores(qi, _key_tile(kst_ref, qi.shape[1]), w_ref[0], qb, f32)
  s_ref[0] = sc
  sel = _seg_member(mem_ref[0], qb, sc.shape[1])

  @pl.when(first)
  def _():
    m_ref[0] = jnp.full(m_ref.shape[1:], STUDENT_NEG, jnp.float32)
    l_ref[0] = jnp.zeros(l_ref.shape[1:], jnp.float32)

  m_old = m_ref[0]  # (QB, 1)
  m_new = jnp.maximum(m_old, jnp.max(jnp.where(sel, sc, STUDENT_NEG), axis=1, keepdims=True))
  e = jnp.exp(jnp.where(sel, sc - m_new, -jnp.inf))
  l_ref[0] = l_ref[0] * jnp.exp(m_old - m_new) + jnp.sum(e, axis=1, keepdims=True)
  m_ref[0] = m_new


def kd_student_fwd_stats(qi_blk, w_blk, kst, meta: meta_lib.UnionMeta, *, interpret=False, f32=False):
  """kd_student_fwd plus the per-block softmax statistics of the student over each query's selected slots:
  (scores [cap, QB, SEG], running max m [NB_c, QB, 1] (floor STUDENT_NEG), sum l [NB_c, QB, 1] of exp(score - m));
  blocks without a segment keep m = STUDENT_NEG, l = 0. Saves the XLA passes that re-read the scores for the max
  and the sum."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c, qbj, d = qi_blk.shape
  j = qbj // qb
  blk, seg3, ins = _student_specs(meta, qbj, d, qb, j, seg)
  gs = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=ins
      + [pl.BlockSpec((1, 1, seg), seg3), pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=[pl.BlockSpec((1, qb, seg), seg3), pl.BlockSpec((1, qb, 1), blk), pl.BlockSpec((1, qb, 1), blk)],
  )
  m0 = jnp.full((nb_c, qb, 1), STUDENT_NEG, jnp.float32)
  l0 = jnp.zeros((nb_c, qb, 1), jnp.float32)
  return pl.pallas_call(
      functools.partial(_kd_student_fwd_stats_kernel, qb=qb, f32=f32),
      grid_spec=gs,
      out_shape=[
          jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32),
          jax.ShapeDtypeStruct((nb_c, qb, 1), jnp.float32),
          jax.ShapeDtypeStruct((nb_c, qb, 1), jnp.float32),
      ],
      input_output_aliases={_NPF + 4: 1, _NPF + 5: 2},  # m0 / l0 after kst, qi, w, mem
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_kd_student_fwd",
  )(
      *_seg_scalars(meta), kst, qi_blk, w_blk, segment_mem(meta), m0, l0
  )  # pylint: disable=protected-access


def kd_student_bwd(qi_blk, w_blk, kst, ds, meta: meta_lib.UnionMeta, *, interpret=False, f32=False):
  """Gradients of the student scores: (dqi_blk [NB_c, QB * J, D] f32, dw_blk [NB_c, QB, J] f32, dk_staged
  [cap * SEG, D] f32 in segment layout; rows of segments past num_seg are not written)."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c, qbj, d = qi_blk.shape
  j = qbj // qb
  blk, seg3, ins = _student_specs(meta, qbj, d, qb, j, seg)
  gs = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=ins
      + [pl.BlockSpec((1, qb, seg), seg3), pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=[
          pl.BlockSpec((1, qbj, d), blk),
          pl.BlockSpec((1, qb, j), blk),
          pl.BlockSpec((seg, d), lambda s, ns, g: (s, 0)),
      ],
  )
  # blocks without segments keep the zeros of the aliased inputs
  zq = jnp.zeros((nb_c, qbj, d), jnp.float32)
  zw = jnp.zeros((nb_c, qb, j), jnp.float32)
  return pl.pallas_call(
      functools.partial(_kd_student_bwd_kernel, qb=qb, cap=cap, f32=f32),
      grid_spec=gs,
      out_shape=[
          jax.ShapeDtypeStruct((nb_c, qbj, d), jnp.float32),
          jax.ShapeDtypeStruct((nb_c, qb, j), jnp.float32),
          jax.ShapeDtypeStruct((cap * seg, d), jnp.float32),
      ],
      input_output_aliases={_NPF + 4: 0, _NPF + 5: 1},  # zq / zw after the 4 inputs
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_kd_student_bwd",
  )(
      *_seg_scalars(meta), kst, qi_blk, w_blk, ds, zq, zw
  )  # pylint: disable=protected-access


def kd_student_bwd_from_logq(qi_blk, w_blk, kst, g, logq, gsum, meta: meta_lib.UnionMeta, *, interpret=False, f32=False):
  """kd_student_bwd with the log-softmax gradient formed in the kernel: g, logq [cap, QB, SEG] f32 (the logq
  cotangent and the saved log-probabilities of the chunk), gsum [cap, QB, 1] f32 (each query's sum of g over its
  selected slots in all of its block's segments, gathered per segment). Saves writing and re-reading ds."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c, qbj, d = qi_blk.shape
  j = qbj // qb
  blk, seg3, ins = _student_specs(meta, qbj, d, qb, j, seg)
  gs = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=ins
      + [
          pl.BlockSpec((1, qb, seg), seg3),
          pl.BlockSpec((1, qb, seg), seg3),
          pl.BlockSpec((1, qb, 1), seg3),
          pl.BlockSpec((1, 1, seg), seg3),
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=[
          pl.BlockSpec((1, qbj, d), blk),
          pl.BlockSpec((1, qb, j), blk),
          pl.BlockSpec((seg, d), lambda s, ns, g: (s, 0)),
      ],
  )
  zq = jnp.zeros((nb_c, qbj, d), jnp.float32)
  zw = jnp.zeros((nb_c, qb, j), jnp.float32)
  return pl.pallas_call(
      functools.partial(_kd_student_bwd_kernel, qb=qb, cap=cap, f32=f32, from_logq=True),
      grid_spec=gs,
      out_shape=[
          jax.ShapeDtypeStruct((nb_c, qbj, d), jnp.float32),
          jax.ShapeDtypeStruct((nb_c, qb, j), jnp.float32),
          jax.ShapeDtypeStruct((cap * seg, d), jnp.float32),
      ],
      input_output_aliases={_NPF + 7: 0, _NPF + 8: 1},  # zq / zw after the 7 inputs
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_kd_student_bwd",
  )(*_seg_scalars(meta), kst, qi_blk, w_blk, g, logq, gsum, segment_mem(meta), zq, zw)


def scatter_keys_sc(dk, m, num_keys):
  """dK[key] += segment-layout rows (SparseCore scatter-add over the staged keys, the attention's dKV path: dead
  segments and pad slots carry keys outside every tile, so their rows are never read). With DET_SCATTER and the
  fine ranges of the metadata, each key is summed by one subcore in block order: bitwise reproducible."""
  keys = scatter_rows(m, num_keys)
  if DET_SCATTER:
    _require_fine_ranges(m)
    out = sc_scatter_add_det([dk], [keys], [m.x_ranges_fine], num_keys)
  else:
    out = sc_scatter_add_multi([dk], [keys], num_keys, seg=m.seg, ranges=[block_ranges(m, num_keys)])
  return out[:num_keys]


_scatter_keys_sc = scatter_keys_sc  # former name


def _scatter_keys_xla(dk, m, num_keys):
  live = jnp.repeat(jnp.arange(m.num_seg_cap) < m.num_seg, m.seg)
  return (
      jnp.zeros((num_keys, dk.shape[1]), jnp.float32)
      .at[staged_indices(m, num_keys)]
      .add(jnp.where(live[:, None], dk, 0.0))
  )


def kd_student_parts(num_keys: int, *, gather=None, scatter=None, interpret=False, f32=False):
  """(fwd, bwd) of the Pallas student on one chunk, without autodiff: fwd(qi_blk, w_blk, k_full, m, dep) -> scores
  [cap, QB, SEG]; bwd(qi_blk, w_blk, k_full, m, dep, ds) -> (dqi_blk, dw_blk, dk_full) in the input dtypes. Both stage
  the chunk's key rows themselves (gather(x_u32, rows, n_valid), default the SparseCore gather): keeping them across
  forward / backward would hold cap * SEG * KW * 4 bytes per chunk (~0.4 GB at 32K) for all chunks of the layer.
  scatter(dk_staged, m, num_keys) -> dk_full (default XLA: the SparseCore scatter-add (_scatter_keys_sc) is ~70 ms
  faster per 32K step but its padded f32 output and staging pushed a 32K training step 0.37 GB over HBM)."""
  gather = gather or (lambda x, r, n: sc_gather(x, r, n))  # pylint: disable=unnecessary-lambda
  scatter = scatter or _scatter_keys_xla

  def stage(k_full, m, dep):
    rows = staged_indices(m, num_keys)
    if dep is not None:  # the gather waits for dep's producer (bounds how many chunks' staging the scheduler hoists)
      rows = _after(rows, dep)
    return gather(pack_key128(k_full), rows, m.num_seg * m.seg)

  def fwd(qi_blk, w_blk, k_full, m, dep=None):
    return kd_student_fwd(qi_blk, w_blk.astype(jnp.float32), stage(k_full, m, dep), m, interpret=interpret, f32=f32)

  def bwd(qi_blk, w_blk, k_full, m, dep, ds):
    kst = stage(k_full, m, dep)
    dqi, dw, dk = kd_student_bwd(qi_blk, w_blk.astype(jnp.float32), kst, ds, m, interpret=interpret, f32=f32)
    dk_full = scatter(dk, m, num_keys)
    return dqi.astype(qi_blk.dtype), dw.astype(w_blk.dtype), dk_full.astype(k_full.dtype)

  return fwd, bwd


def make_kd_student(meta: meta_lib.UnionMeta, num_keys: int, *, gather=None, scatter=None, interpret=False, f32=False):
  """f(qi_blk, w_blk, k_full) -> student scores [cap, QB, SEG] of one chunk, differentiable in all three (k_full
  [S, D]: its gradient is the scatter-add of the segment-layout dk over the staged rows). gather / scatter as in
  kd_student_parts. f32: float32 MXU operands at HIGHEST precision (to follow the fp32 indexer scores). The segment
  table goes through the custom_vjp as an argument (no closure over traced values: the layer is rematerialized)."""
  fwd, bwd = kd_student_parts(num_keys, gather=gather, scatter=scatter, interpret=interpret, f32=f32)

  @jax.custom_vjp
  def f(qi_blk, w_blk, k_full, m, dep):
    return fwd(qi_blk, w_blk, k_full, m, dep)

  def f_fwd(qi_blk, w_blk, k_full, m, dep):
    return fwd(qi_blk, w_blk, k_full, m, dep), (qi_blk, w_blk, k_full, m, dep)

  def f_bwd(res, ds):
    return bwd(*res, ds) + (None, None)

  f.defvjp(f_fwd, f_bwd)
  return lambda qi_blk, w_blk, k_full, dep=None: f(
      qi_blk, w_blk, k_full, meta, None if dep is None else jax.lax.stop_gradient(dep)
  )


def fwd_v4(q_abs, c, k_pe, sink, meta: meta_lib.UnionMeta, *, heads, out_f32=False):
  """SparseCore gather + TensorCore streaming forward (one layer, no chunking)."""
  s_keys = c.shape[0]
  x = pack_latent384(c, k_pe)
  idx = staged_indices(meta, s_keys)
  staged = sc_gather(x, idx, meta.num_seg * meta.seg)
  return fwd_staged(q_abs, staged, sink, meta, heads=heads, out_f32=out_f32)


def chunk_metas(idx, valid, num_keys, heads, *, num_chunks, seg=512, cap_frac=None, qb=None, precompute_all=True):
  """Per-chunk metadata (integers, outside any custom_vjp) + overflow flag per chunk. qb defaults to 256 // heads.
  The union is per query block and chunks are contiguous block ranges, so the union is built once for all blocks and
  sliced; only the (small) segment tables are per chunk."""
  t = idx.shape[0]
  qb = qb or 256 // heads
  tc_chunk = t // num_chunks
  nb_c = tc_chunk // qb
  ukey, umem, usize = meta_lib.union_core(idx, valid, num_keys, qb, seg)
  metas, over = [], []
  for i in range(num_chunks):
    sl = slice(i * nb_c, (i + 1) * nb_c)
    core = (ukey[sl], umem[sl], usize[sl])
    cap = None if cap_frac is None else max(8, -(-int(nb_c * cap_frac) // 8) * 8)
    m = meta_lib.union_meta(None, None, num_keys, qb, seg, core=core, num_seg_cap=cap)
    if precompute_all:
      m = precompute(m, num_keys)
    metas.append(m)
    over.append(meta_lib.needed_segments(core[2], seg) > m.num_seg_cap)
  return metas, jnp.stack(over)


def fwd_v4_chunked(q_abs, x, sink, metas, *, heads, out_f32=False):
  """Query blocks split into len(metas) groups; chunk i's SparseCore gather does not depend on chunk i-1's
  TensorCore compute, so the scheduler may run them concurrently. x = pack_latent384(c, k_pe)."""
  s_keys = x.shape[0]
  t = q_abs.shape[0]
  tc_chunk = t // len(metas)
  outs, lses = [], []
  for i, m in enumerate(metas):
    staged = sc_gather(x, staged_indices(m, s_keys), m.num_seg * m.seg)
    o, lse = fwd_staged(q_abs[i * tc_chunk : (i + 1) * tc_chunk], staged, sink, m, heads=heads, out_f32=out_f32)
    outs.append(o)
    lses.append(lse)
  return jnp.concatenate(outs, 0), jnp.concatenate(lses, 0)


# ------------------------------------------------------------------------------------------------ TC backward on staged rows
DLW = 640  # partial dL row width written for the reduction (576 used; 128-lane multiple for SparseCore indirect)


def _bwd_staged_kernel(
    ns_ref,
    grp_ref,
    rows_ref,
    mem_ref,
    qc_ref,
    qpe_ref,
    do_ref,
    lse_ref,
    delta_ref,
    dq_ref,
    dl_ref,
    dqc,
    dqpe,
    *,
    seg,
    heads,
    cap,
    fuse=False,
    r_ref=None,
    t_ref=None,
    lq_ref=None,
    g_ref=None,
    dlq_ref=None,
    kl_ref=None,
    qsplit=False,
    dqp_ref=None,
):
  """One segment of the backward: p from the saved lse, dQ accumulated over the block's (consecutive) segments in f32
  VMEM, the segment's partial dL rows written for the dKV scatter-add."""
  # r_ref (1, M, 1) / t_ref (1, QB, SEG) (fused sub-tiled path only): the sparse KD teacher of the segment from the
  # probabilities this pass computes anyway, t[q, j] = (1 / (H + eps)) sum_h p_h(q, j) r_h(q), r = exp(lse - lse_ns)
  # (0 where the row selected nothing): the quantity kd_teacher_staged computes as exp(z - lse_ns), without its second
  # QK product (rounding differs in the last bits: a product of two exponentials instead of one)
  # lq_ref (1, QB, SEG) / g_ref (8, 128) / dlq_ref (1, QB, SEG) / kl_ref (1, 1, 128) (with r_ref, instead of t_ref): the
  # KL of that teacher against the cached student log-probabilities on the selected slots is formed here too
  # (kl_from_logq): the segment's KL sum and its gradient w.r.t. logq, g * d/dlogq, without writing the teacher out
  # qsplit / dqp_ref (dsa_q_split): q comes in as (q_lat, q_pe) and dQ goes out as dq_ref (M, 512) and dqp_ref (M, 64)
  s = pl.program_id(0)
  ns = ns_ref[0]
  b = grp_ref[s]
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != b)
  last = jnp.logical_or(s == ns - 1, grp_ref[jnp.minimum(s + 1, cap - 1)] != b)
  m_rows = qc_ref.shape[1]
  dvh = tc.DV_HALF

  @pl.when(first)
  def _():
    dqc[...] = jnp.zeros_like(dqc)
    dqpe[...] = jnp.zeros_like(dqpe)

  def write_dq_fused():
    if dqp_ref is None:
      dq_ref[0] = dqc[...].astype(dq_ref.dtype)
    else:
      dq_ref[0] = dqc[:, : 2 * dvh].astype(dq_ref.dtype)
      dqp_ref[0] = dqc[:, 2 * dvh :].astype(dqp_ref.dtype)

  if fuse and SUBT_BWD > 1:
    sub = seg // SUBT_BWD
    qf, do = _q_tile(qc_ref, qpe_ref, qsplit), do_ref[0]
    lse, delta = _safe_lse(lse_ref[0]), delta_ref[0]
    bits_all = mem_ref[...]
    dq_acc = dqc[...]
    kl_acc = jnp.zeros((), jnp.float32)
    qf32, do32 = (qf.astype(jnp.float32), do.astype(jnp.float32)) if tc.EXACT_DEBUG else (qf, do)
    for j in range(SUBT_BWD):
      lat = _lat_tile(rows_ref.at[pl.ds(j * sub, sub), :])
      z = tc._nt(qf, lat)  # pylint: disable=protected-access
      p = jnp.exp(_add_bias(z, _mask_bias(bits_all[:, j * sub : (j + 1) * sub], m_rows // heads, sub), heads) - lse)
      if t_ref is not None:
        qb_ = m_rows // heads
        t_ref[0, :, j * sub : (j + 1) * sub] = jnp.sum((p * r_ref[0]).reshape(qb_, heads, sub), axis=1) * (
            1.0 / (heads + 1e-8)
        )
      if lq_ref is not None:
        qb_ = m_rows // heads
        tt = jnp.sum((p * r_ref[0]).reshape(qb_, heads, sub), axis=1) * (1.0 / (heads + 1e-8))
        rr = jax.lax.broadcasted_iota(jnp.int32, (qb_, sub), 0)
        sel = jnp.bitwise_and(jnp.right_shift(jnp.broadcast_to(bits_all[:, j * sub : (j + 1) * sub], (qb_, sub)), rr), 1)
        sel = sel == 1
        tv = jnp.where(sel, tt, 0.0)
        lqv = jnp.where(sel, lq_ref[0, :, j * sub : (j + 1) * sub], 0.0)
        mq = jnp.minimum(lqv, 0.0)
        amax = jnp.maximum(mq, _LOG_KD_EPS)
        lse_q = amax + jnp.log1p(jnp.exp(-jnp.abs(mq - _LOG_KD_EPS)))  # log(Q + EPS) as jnp.logaddexp
        kl_acc = kl_acc + jnp.sum(jnp.where(sel, tv * (jnp.log(tv + _KD_EPS) - lse_q), 0.0))
        # d/dlogq of -tv * log(Q + EPS): the logaddexp's logistic and jnp.minimum's balanced tie (0.5 at logq = 0)
        bal = jnp.where(lqv < 0.0, 1.0, jnp.where(lqv == 0.0, 0.5, 0.0))
        logi = 1.0 / (1.0 + jnp.exp(-(mq - _LOG_KD_EPS)))
        dlq_ref[0, :, j * sub : (j + 1) * sub] = jnp.where(sel, -(g_ref[0:1, 0:1] * tv) * logi * bal, 0.0)
      dp = tc._nt(do, lat[:, : 2 * dvh])  # pylint: disable=protected-access
      ds = p * (dp - delta)
      dsb, pb = ds.astype(tc._mm()), p.astype(tc._mm())  # pylint: disable=protected-access
      dq_acc = dq_acc + tc._nn(dsb, lat)  # pylint: disable=protected-access
      dlq = tc._tn(dsb, qf32)  # pylint: disable=protected-access
      dl_ref[pl.ds(j * sub, sub), : 2 * dvh] = dlq[:, : 2 * dvh] + tc._tn(pb, do32)  # pylint: disable=protected-access
      dl_ref[pl.ds(j * sub, sub), 2 * dvh : 2 * dvh + 64] = dlq[:, 2 * dvh :]
    dl_ref[:, 2 * dvh + 64 :] = jnp.zeros((seg, DLW - 576), jnp.float32)
    dqc[...] = dq_acc
    if kl_ref is not None:
      kl_ref[0] = jnp.full((1, 128), kl_acc, jnp.float32)

    @pl.when(last)
    def _():
      write_dq_fused()

    return
  if fuse:  # one (SEG, 576) operand; qc_ref holds the whole q (M, 576); dqc accumulates (M, 576)
    lat = _lat_tile(rows_ref)
    qf, do = _q_tile(qc_ref, qpe_ref, qsplit), do_ref[0]
    z = tc._nt(qf, lat)  # pylint: disable=protected-access
    if MASK_BIAS:
      p = jnp.exp(_add_bias(z, _mask_bias(mem_ref[...], m_rows // heads, seg), heads) - _safe_lse(lse_ref[0]))
    else:
      p = jnp.where(tc._member_mask(mem_ref[...], m_rows, seg, heads), jnp.exp(z - _safe_lse(lse_ref[0])), 0.0)  # pylint: disable=protected-access
    dp = tc._nt(do, lat[:, : 2 * dvh])  # pylint: disable=protected-access
    ds = p * (dp - delta_ref[0])
    dsb, pb = ds.astype(tc._mm()), p.astype(tc._mm())  # pylint: disable=protected-access
    if tc.EXACT_DEBUG:
      qf, do = qf.astype(jnp.float32), do.astype(jnp.float32)
    dqc[...] += tc._nn(dsb, lat)  # pylint: disable=protected-access
    dlq = tc._tn(dsb, qf)  # pylint: disable=protected-access  (SEG, 576)
    dl_ref[:, : 2 * dvh] = dlq[:, : 2 * dvh] + tc._tn(pb, do)  # pylint: disable=protected-access
    dl_ref[:, 2 * dvh : 2 * dvh + 64] = dlq[:, 2 * dvh :]
    dl_ref[:, 2 * dvh + 64 :] = jnp.zeros((seg, DLW - 576), jnp.float32)

    @pl.when(last)
    def _():
      write_dq_fused()

    return
  c_lo, c_hi, kpe = tc._split3(rows_ref[:, : tc.W])  # pylint: disable=protected-access
  qc, qpe, do = qc_ref[0], qpe_ref[0], do_ref[0]
  z = tc._nt(qc[:, :dvh], c_lo) + tc._nt(qc[:, dvh:], c_hi) + tc._nt(qpe, kpe)  # pylint: disable=protected-access
  p = jnp.where(tc._member_mask(mem_ref[...], m_rows, seg, heads), jnp.exp(z - _safe_lse(lse_ref[0])), 0.0)  # pylint: disable=protected-access
  dp = tc._nt(do[:, :dvh], c_lo) + tc._nt(do[:, dvh:], c_hi)  # pylint: disable=protected-access
  ds = p * (dp - delta_ref[0])
  dsb, pb = ds.astype(tc._mm()), p.astype(tc._mm())  # pylint: disable=protected-access
  if tc.EXACT_DEBUG:
    qc, qpe, do = qc.astype(jnp.float32), qpe.astype(jnp.float32), do.astype(jnp.float32)
  dqc[:, :dvh] += tc._nn(dsb, c_lo)  # pylint: disable=protected-access
  dqc[:, dvh:] += tc._nn(dsb, c_hi)  # pylint: disable=protected-access
  dqpe[...] += tc._nn(dsb, kpe)  # pylint: disable=protected-access
  dl_ref[:, :dvh] = tc._tn(dsb, qc[:, :dvh]) + tc._tn(pb, do[:, :dvh])  # pylint: disable=protected-access
  dl_ref[:, dvh : 2 * dvh] = tc._tn(dsb, qc[:, dvh:]) + tc._tn(pb, do[:, dvh:])  # pylint: disable=protected-access
  dl_ref[:, 2 * dvh : 2 * dvh + 64] = tc._tn(dsb, qpe)  # pylint: disable=protected-access
  dl_ref[:, 2 * dvh + 64 :] = jnp.zeros((seg, DLW - 576), jnp.float32)

  @pl.when(last)
  def _():
    if dqp_ref is None:
      dq_ref[0] = jnp.concatenate([dqc[...], dqpe[...]], axis=1).astype(dq_ref.dtype)
    else:
      dq_ref[0] = dqc[...].astype(dq_ref.dtype)
      dqp_ref[0] = dqpe[...].astype(dqp_ref.dtype)


def bwd_staged(
    q_abs,
    staged,
    meta: meta_lib.UnionMeta,
    lse,
    delta,
    do,
    *,
    heads,
    interpret=False,
    fuse=None,
    blk_off=0,
    prev=None,
    blocked=False,
    kd_ratio=None,
    dep=None,
    kd_lq=None,
    kd_g=None,
    pass_staged=False,
):
  """Returns dq_abs [T, H, 576] (q dtype, rounded once from the f32 accumulator; f32 if DQ_OUT_IN_Q_DTYPE is off)
  and partial dL rows [cap * SEG, DLW] f32 (segment order; pad slots are 0).
  GATHER_SLOTS: pass_staged also returns `staged` itself, last, as an output aliased to the input (unchanged, nothing
  written): the buffer's next writer (the in-place gather of a later chunk) then depends on this call.
  kd_ratio [T / QB, QB * H, 1] f32 (blocked, fused sub-tiled path only): also returns the chunk's sparse KD teacher
  [cap, QB, SEG] f32 (see _bwd_staged_kernel; kd_ratio = exp(lse - lse_ns), 0 where nothing was selected).
  blocked: q_abs, lse, delta, do, prev and dq in the block shape [T / QB, QB * H, ...] (see fwd_staged).
  q_abs may be the pair (q_lat, q_pe) (see _q_tile): dq (and prev) are then the pair (dq_lat, dq_pe) too."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  split = _is_split(q_abs)
  q0 = _q_lead(q_abs)
  if blocked:
    nb, m_rows, _ = q0.shape
    h = m_rows // qb
    t = nb * qb
    q = q_abs
  else:
    t, h, _ = q0.shape
    nb, m_rows = t // qb, qb * h
    q = _q_map(lambda x: x.reshape(nb, m_rows, x.shape[-1]), q_abs)
  fuse = FUSE if fuse is None else fuse
  whole = fuse and not split  # one (M, 576) query block (and an unread dummy for q_pe)
  dq_dtype = q0.dtype if DQ_OUT_IN_Q_DTYPE else jnp.float32
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  mem = segment_mem(meta)
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=(meta.num_seg,),
      in_specs=[
          _stage_spec(seg),
          pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
          pl.BlockSpec((1, m_rows, 576 if whole else 512), blk),
          pl.BlockSpec((1, 8, 128), lambda *_: (0, 0, 0)) if whole else pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
      ],
      out_specs=[
          pl.BlockSpec((1, m_rows, 512 if split else 576), blk),
          pl.BlockSpec((seg, DLW), lambda s, ns, g: (s, 0)),
      ],
      scratch_shapes=[pltpu.VMEM((m_rows, 576 if fuse else 512), jnp.float32), pltpu.VMEM((m_rows, 64), jnp.float32)],
  )
  kern0 = functools.partial(_bwd_staged_kernel, seg=seg, heads=h, cap=cap, fuse=fuse, qsplit=split and fuse)
  n_in = _NPF + 7  # scalar prefetch + the 7 inputs (staged, mem, q, q_pe, do, lse, delta)
  with_t = kd_ratio is not None
  with_kl = kd_lq is not None
  if with_kl and not with_t:
    raise ValueError("bwd_staged: kd_lq needs kd_ratio")
  # extra inputs after delta, in order: KD ratio (blocked VMEM block), [cached student logq (segment block), the KL
  # cotangent (8, 128)], whole-layer dQ to update in place (HBM), and a dependency token (HBM, unread: orders its
  # producer before this call's in-place write)
  in_specs, out_specs = list(grid_spec.in_specs), list(grid_spec.out_specs)
  extra, aliases = [], {}
  seg3 = lambda s, ns, g: (s, 0, 0)  # noqa: E731
  if with_t:
    if not (blocked and fuse and SUBT_BWD > 1):
      raise ValueError("bwd_staged: kd_ratio needs the blocked, fused, sub-tiled backward")
    in_specs.append(pl.BlockSpec((1, m_rows, 1), blk))
    extra.append(kd_ratio.astype(jnp.float32))
    if with_kl:  # outputs: d logq and the per-segment KL sum (instead of the teacher)
      in_specs += [pl.BlockSpec((1, qb, seg), seg3), pl.BlockSpec((8, 128), lambda *_: (0, 0))]
      extra += [kd_lq.astype(jnp.float32), jnp.full((8, 128), kd_g, jnp.float32)]
      out_specs += [pl.BlockSpec((1, qb, seg), seg3), pl.BlockSpec((1, 1, 128), seg3)]
    else:
      out_specs.append(pl.BlockSpec((1, qb, seg), seg3))
  n_o = len(out_specs) + (1 if split else 0)
  if split:  # dq_pe: the last output
    out_specs.append(pl.BlockSpec((1, m_rows, 64), blk))
  if prev is not None:  # whole-layer dQ from the previous chunk (untouched): output 0 written in place
    if split:  # (dq_lat, dq_pe): outputs 0 and n_o - 1
      in_specs += [pl.BlockSpec(memory_space=pl.ANY)] * 2
      aliases = {n_in + len(extra): 0, n_in + len(extra) + 1: n_o - 1}
      extra += list(prev if blocked else _q_map(lambda x: x.reshape(nb, m_rows, x.shape[-1]), prev))
    else:
      in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
      aliases = {n_in + len(extra): 0}
      extra.append(prev if blocked else prev.reshape(nb, m_rows, 576))
  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra.append(dep)
  if pass_staged:  # staged (operand _NPF) back out unchanged, after every other output
    meta_lib.require(blocked, "bwd_staged: pass_staged needs the blocked layout")
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    aliases[_NPF] = len(out_specs) - 1
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NPF,
      grid=grid_spec.grid,
      in_specs=in_specs,
      out_specs=out_specs,
      scratch_shapes=grid_spec.scratch_shapes,
  )
  n_x = len(extra)

  n_p = 1 if pass_staged else 0  # the passed-through staging buffer: an output ref never touched

  def kern(*refs):
    outs_ = refs[n_in + n_x : n_in + n_x + n_o]
    scratch = refs[n_in + n_x + n_o + n_p :]
    if with_kl:
      kw = {
          "r_ref": refs[n_in],
          "lq_ref": refs[n_in + 1],
          "g_ref": refs[n_in + 2],
          "dlq_ref": outs_[2],
          "kl_ref": outs_[3],
      }
    else:
      kw = {"r_ref": refs[n_in], "t_ref": outs_[2]} if with_t else {}
    if split:
      kw["dqp_ref"] = outs_[-1]
    return kern0(*refs[:n_in], outs_[0], outs_[1], *scratch, **kw)

  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      input_output_aliases=aliases,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 512 if split else 576), dq_dtype),
          jax.ShapeDtypeStruct((cap * seg, DLW), jnp.float32),
      ]
      + ([jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32)] if with_t else [])
      + ([jax.ShapeDtypeStruct((cap, 1, 128), jnp.float32)] if with_kl else [])
      + ([jax.ShapeDtypeStruct((nb, m_rows, 64), dq_dtype)] if split else [])
      + ([jax.ShapeDtypeStruct(staged.shape, staged.dtype)] if pass_staged else []),
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_sparse_mla_bwd_staged",
      cost_estimate=_cost(COST[1] * cap) if COST else None,
  )(
      *_seg_scalars(meta),
      staged,
      mem,
      *(q if split else (q if fuse else q[..., :512], jnp.zeros((1, 8, 128), q.dtype) if fuse else q[..., 512:])),
      do.reshape(nb, m_rows, 512).astype(jnp.bfloat16),
      lse.reshape(nb, m_rows, 1).astype(jnp.float32),
      delta.reshape(nb, m_rows, 1).astype(jnp.float32),
      *extra,
  )
  passed = ()
  if pass_staged:
    outs, passed = list(outs[:-1]), (outs[-1],)
  if split:
    outs = [(outs[0], outs[-1])] + list(outs[1:-1])
  if passed:  # blocked only (checked above): (dq, dl[, teacher | dlogq, kl], staged)
    return tuple(outs) + passed
  if with_kl:
    return outs[0], outs[1], outs[2], outs[3]
  if with_t:
    return outs[0], outs[1], outs[2]
  dq, dl = outs
  if blocked:
    return dq, dl
  return _q_map(lambda x: x.reshape(t, h, x.shape[-1]), dq), dl


def reduce_dl_xla(dl, rows_idx, meta: meta_lib.UnionMeta, num_keys):
  """dKV[key] = sum of partial rows with that key, f32 (XLA segment-sum; reference / fallback). Rows past num_seg and
  pad slots carry zeros, so their (scattered) indices add nothing."""
  n = meta.num_seg * meta.seg
  valid = jnp.arange(dl.shape[0]) < n
  return jax.ops.segment_sum(jnp.where(valid[:, None], dl[:, :576], 0.0), rows_idx, num_segments=num_keys)


# ------------------------------------------------------------------------------------------------ SparseCore scatter-add
def scatter_rows(meta: meta_lib.UnionMeta, num_keys: int):
  """[cap * SEG] key of every staged slot for the dKV scatter: ascending inside a segment, BIG for pad slots and for
  segments past num_seg (they fall outside every key tile)."""
  if meta.x_keys is not None:
    return meta.x_keys
  seg, nb = meta.seg, meta.nb
  nc = meta.ukey.shape[1]
  rows = jnp.take(meta.ukey.reshape(nb * nc, seg), meta.seg_group * nc + meta.seg_start // seg, axis=0)
  live = (jnp.arange(meta.num_seg_cap) < meta.num_seg)[:, None]
  return jnp.where(live & (rows >= 0) & (rows < num_keys), rows, meta_lib.BIG).reshape(-1)


def sc_scatter_add(dl, keys, num_keys, *, seg, key_tile=2048, rows_per_desc=16, nbuf=2, init=None):
  return sc_scatter_add_multi(
      [dl], [keys], num_keys, seg=seg, key_tile=key_tile, rows_per_desc=rows_per_desc, nbuf=nbuf, init=init
  )


def _num_sc_cores():
  try:
    return _cores(pltpu.get_tpu_info().sparse_core.num_cores)
  except ValueError:  # no TPU (CPU tests: metadata only)
    return _cores(2)


def block_ranges(meta: meta_lib.UnionMeta, num_keys: int, key_tile: int = 2048):
  """Scatter ranges per query block instead of per segment: a block's union is ascending and its staged rows are
  contiguous (segments are block-major), so [T+1, NB] absolute row bounds come from one searchsorted per block on
  its union row; 16x fewer (tile, range) pairs than per-512-slot segments."""
  if meta.x_ranges is not None:
    return meta.x_ranges
  seg = meta.seg
  ncores = _num_sc_cores()
  nb = meta.nb
  s_pad = -(-num_keys // (key_tile * ncores)) * key_tile * ncores
  t = s_pad // key_tile
  nseg_b = jnp.maximum((meta.usize + seg - 1) // seg, 1)
  first = jnp.cumsum(nseg_b) - nseg_b
  edges = jnp.arange(t + 1, dtype=jnp.int32) * key_tile
  pos = jax.vmap(lambda r: jnp.searchsorted(r, edges, side="left"))(meta.ukey.reshape(nb, -1)).astype(jnp.int32)
  b = (first * seg)[:, None] + pos  # [NB, T+1]
  b = jnp.where((first < meta.num_seg)[:, None], jnp.minimum(b, meta.num_seg * seg), 0)  # overflowed blocks dropped
  return b.T  # [T+1, NB]


def sc_scatter_add_multi(dls, keyss, num_keys, *, seg, key_tile=2048, rows_per_desc=16, nbuf=2, init=None, ranges=None):
  """Like sc_scatter_add over several partial-row buffers in one call: each key tile is initialised and written back
  once (per-call init / write-back of the f32 dKV cost ~1 ms per call when chained per chunk)."""
  n_in = len(dls)
  dl = dls[0]
  """dKV[k] = sum of dl rows whose key is k, f32, on SparseCore: key tiles of key_tile rows accumulate in shared
  memory by indirect add-DMA (16 rows per descriptor), tiles dealt to the two cores; inside a segment the keys are
  ascending, so a tile's rows of a segment are one contiguous range (bounds from searchsorted). dl [cap*SEG, D] f32
  (D % 128 == 0), keys [cap*SEG] int32. Kernel structure from the scatter-add measurement script (dsa-work)."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  n, d = dl.shape
  sc = pltpu.get_tpu_info().sparse_core
  lanes, ncores, nsub = sc.num_lanes, _cores(sc.num_cores), sc.num_subcores
  nseg = n // seg
  s_pad = -(-num_keys // (key_tile * ncores)) * key_tile * ncores
  t = s_pad // key_tile
  meta_lib.require(
      (ranges is not None or nseg % (nsub * lanes) == 0) and key_tile % nsub == 0 and rows_per_desc % lanes == 0,
      f"sc_scatter_add: {nseg} segments (without ranges) must be a multiple of {nsub * lanes}, key tile {key_tile} of"
      f" {nsub} subcores, rows per descriptor {rows_per_desc} of {lanes} lanes",
  )
  seg_per_sub = nseg // nsub
  rows_per_sub = key_tile // nsub
  rpd = rows_per_desc
  edges = jnp.arange(t + 1, dtype=jnp.int32) * key_tile

  def bounds(kk):
    b = jax.vmap(lambda r: jnp.searchsorted(r, edges, side="left"))(kk.reshape(nseg, seg)).astype(jnp.int32)
    b = (b + (jnp.arange(nseg, dtype=jnp.int32) * seg)[:, None]).T  # [T+1, nseg] absolute row bounds
    return b.reshape(t + 1, nsub, 1, seg_per_sub)  # tile / subcore on untiled leading dims (dynamic offsets)

  if ranges is not None:  # caller-provided [T+1, R] row ranges per input (block_ranges); pad R to nsub * lanes
    r_pad = -(-ranges[0].shape[1] // (nsub * lanes)) * (nsub * lanes)
    seg_per_sub = r_pad // nsub
    bnd = jnp.stack(
        [
            jnp.pad(r, ((0, 0), (0, r_pad - r.shape[1])))
            .reshape(t + 1, seg_per_sub, nsub)
            .transpose(0, 2, 1)
            .reshape(t + 1, nsub, 1, seg_per_sub)
            for r in ranges
        ]
    )  # round robin
  else:
    bnd = jnp.stack([bounds(kk) for kk in keyss])  # [n_in, T+1, nsub, 1, sps]
  meta_lib.require(
      all(x.shape == dl.shape for x in dls),
      f"sc_scatter_add: partial-row inputs differ in shape: {[x.shape for x in dls]}",
  )
  mesh = plsc.VectorSubcoreMesh(num_cores=ncores, num_subcores=nsub, core_axis_name="core", subcore_axis_name="subcore")

  def kernel(bnd_hbm, *rest):
    idx_refs, x_refs, rest = rest[:n_in], rest[n_in : 2 * n_in], rest[2 * n_in :]
    if init is not None:
      init_hbm, o_hbm, bnd_s, buf, iv, lv, zb, shared, lsem, ssem = rest
    else:
      o_hbm, bnd_s, buf, iv, lv, zb, shared, lsem, ssem = rest
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    @pl.loop(0, lanes)
    def _(r):
      @pl.loop(0, d, step=lanes)
      def _(c):
        zb[r, pl.ds(c, lanes)] = jnp.zeros((lanes,), jnp.float32)

    def sc_d(b):  # add-DMA of buffer b; one semaphore per buffer: its reuse waits for its own scatter
      return pltpu.make_async_copy(buf.at[b], shared.at[lv.at[b]], ssem.at[b])

    @pl.loop(0, t // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile

      if init is not None:  # continue an accumulation (previous chunk's dKV) instead of starting from zero
        pltpu.sync_copy(
            init_hbm.at[pl.ds(k0 + sub * rows_per_sub, rows_per_sub)], shared.at[pl.ds(sub * rows_per_sub, rows_per_sub)]
        )
      else:

        @pl.loop(0, rows_per_sub // lanes)
        def _(z):
          pltpu.sync_copy(zb, shared.at[pl.ds(sub * rows_per_sub + z * lanes, lanes)])

      plsc.subcore_barrier()
      for inp in range(n_in):
        x_cur, i_cur = x_refs[inp], idx_refs[inp]

        def ld(r0, b, x_cur=x_cur, i_cur=i_cur):
          return (
              pltpu.make_async_copy(x_cur.at[pl.ds(r0, rpd)], buf.at[b], lsem.at[b]),
              pltpu.make_async_copy(i_cur.at[pl.ds(r0, rpd)], iv.at[b], lsem.at[b]),
          )

        pltpu.sync_copy(bnd_hbm.at[inp, tile, sub], bnd_s.at[0])
        pltpu.sync_copy(bnd_hbm.at[inp, tile + 1, sub], bnd_s.at[1])

        def seg_body(lo, hi, ld=ld):
          loa = (lo // 8) * 8
          nch = (hi - loa + rpd - 1) // rpd

          @pl.when(nch > 0)
          def _():
            for c_ in ld(pl.multiple_of(loa, 8), 0):
              c_.start()

          def ch_body(k, carry):
            b = k % nbuf
            r0 = pl.multiple_of(loa + k * rpd, 8)
            for c_ in ld(r0, b):
              c_.wait()
            for q in range(rpd // lanes):
              rid = r0 + q * lanes + jax.lax.iota(jnp.int32, lanes)
              lv[b, pl.ds(q * lanes, lanes)] = jnp.where(
                  (rid >= lo) & (rid < hi), iv[b, pl.ds(q * lanes, lanes)] - k0, key_tile + jax.lax.iota(jnp.int32, lanes)
              )
            sc_d(b).start(add=True)

            @pl.when(k + 1 < nch)
            def _():
              @pl.when(k + 1 >= nbuf)
              def _():  # buffer (k + 1) % nbuf (and its lv) is reused: its previous scatter must be done
                sc_d((k + 1) % nbuf).wait()

              for c_ in ld(pl.multiple_of(r0 + rpd, 8), (k + 1) % nbuf):
                c_.start()

            return carry

          jax.lax.fori_loop(0, nch, ch_body, 0)

          def dr(k, carry):  # drain the scatters still in flight: those of the last min(nch, nbuf) chunks
            sc_d(k % nbuf).wait()
            return carry

          jax.lax.fori_loop(jnp.maximum(nch - nbuf, 0), nch, dr, 0)

        @pl.loop(0, seg_per_sub // lanes)
        def _(jb):
          lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
          hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
          for l in range(lanes):
            seg_body(lov[l], hiv[l])  # pylint: disable=cell-var-from-loop

      if FENCE_SCATTER:  # this subcore's adds landed before the barrier and the copy-back (see FENCE_SCATTER)
        pltpu.sync_copy(zb.at[pl.ds(0, FENCE_ROWS), pl.ds(0, 128)], shared.at[pl.ds(key_tile, FENCE_ROWS), pl.ds(0, 128)])
      plsc.subcore_barrier()
      pltpu.sync_copy(
          shared.at[pl.ds(sub * rows_per_sub, rows_per_sub)], o_hbm.at[pl.ds(k0 + sub * rows_per_sub, rows_per_sub)]
      )
      plsc.subcore_barrier()

  out = pl.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct((s_pad, d), jnp.float32),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=not DEBUG_CHECKS),
      scratch_types=[
          pltpu.VMEM((2, 1, seg_per_sub), jnp.int32),
          pltpu.VMEM((nbuf, rpd, d), jnp.float32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((lanes, d), jnp.float32),
          pltpu.VMEM_SHARED((key_tile + lanes, d), jnp.float32),
          pltpu.SemaphoreType.DMA((nbuf,)),
          pltpu.SemaphoreType.DMA((nbuf,)),
      ],
      name="dsa_sc_scatter_add",
  )(bnd, *keyss, *dls, *(() if init is None else (init,)))
  return out


# ------------------------------------------------------------------------------------------------ v4 custom_vjp
def visited_rows(metas, qb: int, heads: int, t: int):
  """[T, H, 1] bool: rows of query blocks that own at least one processed segment. Without capacity overflow every
  block has one (an empty block still gets an all-masked segment); with overflow and no replay the blocks whose
  segments fell past the capacity are never visited, so their whole-layer o / lse / dQ blocks are never written."""
  vis = []
  for m in metas:
    nb = (t // len(metas)) // qb
    real = jnp.arange(m.num_seg_cap) < m.num_seg
    vis.append(jnp.zeros((nb,), bool).at[m.seg_group % nb].max(real))
  return jnp.repeat(jnp.concatenate(vis), qb)[:, None, None] & jnp.ones((1, heads, 1), bool)


def _check_args(q_abs, c, k_pe, sink, metas, heads):
  """Trace-time shape checks of make_sparse_mla_v4's arguments (static shapes only: no runtime cost)."""
  if _is_split(q_abs):
    shapes = tuple(x.shape for x in q_abs)
    meta_lib.require(
        len(q_abs) == 2
        and all(len(sh) == 3 for sh in shapes)
        and shapes[0][1:] == (heads, 512)
        and shapes[1] == shapes[0][:2] + (64,)
        and q_abs[0].dtype == q_abs[1].dtype,
        f"sparse MLA: a split query must be (q_lat [T, {heads}, 512], q_pe [T, {heads}, 64]) of one dtype, got"
        f" {shapes}",
    )
  else:
    meta_lib.require(
        q_abs.ndim == 3 and q_abs.shape[1:] == (heads, 576),
        f"sparse MLA: q_abs must be [T, {heads}, 576] (absorbed query, heads={heads}), got {q_abs.shape}",
    )
  meta_lib.require(
      c.ndim == 2 and c.shape[1] == 512 and k_pe.shape == (c.shape[0], 64),
      f"sparse MLA: c must be [S, 512] and k_pe [S, 64], got {c.shape} and {k_pe.shape}",
  )
  meta_lib.require(sink.shape == (heads,), f"sparse MLA: sink must be [{heads}], got {sink.shape}")
  meta_lib.require(
      isinstance(metas, (list, tuple)) and len(metas) >= 1,
      "sparse MLA: metas must be the list of per-chunk tables from chunk_metas_fast",
  )
  t, n = _q_lead(q_abs).shape[0], len(metas)
  qb = metas[0].qb
  meta_lib.require(t % (n * qb) == 0, f"sparse MLA: {t} queries must split into {n} chunks of whole {qb}-query blocks")
  for i, m in enumerate(metas):
    meta_lib.require(
        m.qb == qb and m.nb == t // n // qb,
        f"sparse MLA: chunk {i} table covers {m.nb} blocks of {m.qb} queries, expected {t // n // qb} of" f" {qb}",
    )
    meta_lib.require(
        m.num_keys in (0, c.shape[0]),
        f"sparse MLA: chunk {i} table was built for {m.num_keys} keys, the latent has {c.shape[0]} rows",
    )


def make_sparse_mla_v4(
    heads,
    keep_staging=False,
    scatter_groups=1,
    reverse_bwd=False,
    residual_name=None,
    return_lse=False,
    zero_dropped=None,
    lane_stats=None,
    kd_chunk=None,
    kd_shared=(False, False, True),
    kd_bwd_only=False,
    kd_kl_kernel=False,
    sched_anchor=None,
):
  """f(q_abs [T,H,576], c [S,512], k_pe [S,64], sink [H], metas) -> o [T,H,512]; metas from chunk_metas (a list, one
  per query chunk; cap must be a multiple of 16 segments). Forward: per chunk SparseCore gather -> TensorCore
  streaming kernel. Backward: per chunk SparseCore re-gather -> TensorCore (dQ, partial dL rows) -> SparseCore
  scatter-add (dKV, f32). Chunks have no cross dependencies, so SparseCore and TensorCore work can overlap.
  q_abs may also be the pair (q_lat [T,H,512], q_pe [T,H,64]); its gradient is then the pair too (see _q_tile)."""

  # residual_name: checkpoint name of the f32 output and lse residuals (a remat policy that saves it skips the
  # forward recompute). return_lse: also return lse [T, H] (with the sink), the max logit [T, H] over the selected
  # keys without the sink (QK-Clip) and the lse [T, H] over the selected keys without the sink (sparse KD teacher);
  # no gradient flows through them.

  # kd_chunk(teacher, meta, qi_c, wi_c, ki) -> (KL sum, rows) (needs return_lse and FULL_BUFFERS): the sparse KD is
  # computed inside the kernel's forward / backward, chunk by chunk, on the staged rows the attention gathered anyway:
  # the forward's teacher uses the forward's staged rows, the backward recomputes it from the backward's re-gathered
  # rows and differentiates the student there (two latent gathers per chunk instead of four: no separate teacher
  # gather, and nothing for the layer's rematerialization to redo). f then also takes (qi_blk [NB, QB * J, D],
  # wi_blk [NB, QB, J], ki [S, D]) and returns (KL sum, rows) after the statistics.
  # kd_shared: one flag per KD input. False: the input is split by query chunk along axis 0 (chunk i gets rows
  # [i * L, (i + 1) * L), L = rows / chunks) and kd_chunk sees only that slice; True: kd_chunk sees the whole input
  # (its gradient is summed over the chunks). The default is the student form above (qi_blk, wi_blk per chunk, ki
  # shared); a shared IndexCache layer passes its cached student instead, kd_chunk(teacher, meta, logq_c, rows_c).

  # kd_bwd_only (with kd_chunk): the forward computes no teacher and no KL (its KL output is 0, still carrying the
  # gradient of whatever uses it); the backward computes each chunk's teacher (from the backward kernel with
  # TEACHER_IN_BWD, else the teacher kernel on the re-gathered rows), the KL value and its gradient. f then takes a
  # scalar probe before the KD inputs; the probe's cotangent is the KL sum of the call (the value the forward would
  # have returned), so a caller differentiating w.r.t. the probe gets the KD loss without a forward teacher.
  zero_dropped = ZERO_DROPPED if zero_dropped is None else zero_dropped

  def _kd_args(kd, i, n_chunks):
    """Chunk i's view of the KD inputs: per-chunk inputs (kd_shared False) sliced along axis 0, shared ones whole."""
    out = []
    for x, sh in zip(kd, kd_shared):
      if sh:
        out.append(x)
      else:
        if x.shape[0] % n_chunks:
          raise ValueError(f"make_sparse_mla_v4: per-chunk KD input of {x.shape[0]} rows for {n_chunks} chunks")
        rows = x.shape[0] // n_chunks
        out.append(x[i * rows : (i + 1) * rows])
    return out

  @jax.custom_vjp
  def f(q_abs, c, k_pe, sink, metas):
    out, _ = _fwd(q_abs, c, k_pe, sink, metas)
    return out

  def _fwd(q_abs, c, k_pe, sink, metas, kd=None):
    _check_args(q_abs, c, k_pe, sink, metas, heads)
    x = pack_latent384(c, k_pe)
    s_keys = x.shape[0]
    q0 = _q_lead(q_abs)
    tcn = q0.shape[0] // len(metas)
    outs, lses, stages = [], [], []
    prev = None  # FULL_BUFFERS: whole-layer q / o / lse; the first chunk allocates o / lse (its blocks only are
    # written), every later chunk writes its blocks in place
    hist = []
    t_all, h_all = q0.shape[0], q0.shape[1]
    qb0 = metas[0].qb
    q_blk = _q_map(lambda y: y.reshape(t_all // qb0, qb0 * h_all, y.shape[-1]), q_abs) if FULL_BUFFERS else None
    kl_tot = kd_rows = jnp.zeros((), jnp.float32)
    kd_deps = []
    # FWD_GATHER_SLOTS: the staging rotates through INFLIGHT fixed buffers instead of an explicit ordering dependency:
    # chunk i gathers in
    # place into the buffer chunk i - INFLIGHT's forward kernel handed back (the first INFLIGHT chunks allocate them).
    # Needs that kernel to be the staging's only reader (no forward KD teacher on the staged rows, staging not kept).
    fslots = bool(
        FWD_GATHER_SLOTS
        and INFLIGHT
        and FULL_BUFFERS
        and not keep_staging
        and (kd is None or kd_bwd_only)
        and len({int(m.num_seg_cap) for m in metas}) == 1
    )
    free_stage = {}
    for i, m in enumerate(metas):
      gidx = staged_indices(m, s_keys)
      if not fslots and INFLIGHT and FULL_BUFFERS and i >= INFLIGHT:
        # at most INFLIGHT staging buffers alive: gather i waits for chunk i - INFLIGHT's compute (in a model the
        # scheduler would otherwise hoist every SparseCore gather and keep all chunks' staging alive at once)
        gidx = _after(gidx, hist[i - INFLIGHT][1])
        if kd is not None and not kd_bwd_only:  # ... including the KD that reads the same staged rows
          gidx = _after(gidx, kd_deps[i - INFLIGHT])
      staged = sc_gather(x, gidx, m.num_seg * m.seg, out=free_stage.pop(i - INFLIGHT) if fslots and i >= INFLIGHT else None)
      if FULL_BUFFERS:
        # sched_anchor ((chunk, group id), ...): this chunk's forward kernel joins XLA scheduling group `group id`, the
        # group of the layer's expert-weight all-gathers (dsa_expert_ag_anchor), so the scheduler overlaps them with
        # it. Set inside the forward rule only: the backward kernels are not annotated.
        anchor_gid = [g for c, g in (sched_anchor or ()) if i == c % len(metas)]
        anchor_ctx = (
            xla_metadata.set_xla_metadata(_scheduling_group_id=anchor_gid[0]) if anchor_gid else contextlib.nullcontext()
        )
        with anchor_ctx:
          prev = fwd_staged(
              q_blk,
              staged,
              sink,
              m,
              heads=heads,
              out_f32=True,
              blk_off=i * (tcn // m.qb),
              prev=prev,
              with_max=return_lse,
              blocked=True,
              lanes=lane_stats,
              **({"pass_staged": True} if fslots else {}),
          )
        if fslots:
          free_stage[i], prev = prev[2], prev[:2]
        hist.append(prev)
        if kd is not None and not kd_bwd_only:  # this chunk's lse lanes are final: teacher + KL on the staged rows
          nb_c = tcn // m.qb
          stats_i = jax.lax.stop_gradient(prev[1][i * nb_c : (i + 1) * nb_c])  # this chunk's rows only (see lblk)
          teacher = kd_teacher_staged(q_blk, staged, stats_i, m, heads=heads, blk_off=i * nb_c)
          kl_i, r_i = kd_chunk(teacher, m, *_kd_args(kd, i, len(metas)))
          kl_tot, kd_rows = kl_tot + kl_i, kd_rows + jax.lax.stop_gradient(r_i)
          kd_deps.append(jax.lax.stop_gradient(jnp.asarray(kl_i, jnp.float32)))
      else:
        q_i = _q_map(lambda y, i=i: y[i * tcn : (i + 1) * tcn], q_abs)
        o, lse = fwd_staged(q_i, staged, sink, m, heads=heads, out_f32=True)
        outs.append(o)
        lses.append(lse)
      stages.append(staged if keep_staging else None)
    if FULL_BUFFERS:  # back from the block shape once per layer
      o32 = prev[0].reshape(t_all, h_all, prev[0].shape[-1])
      lse = prev[1].reshape(t_all, h_all, prev[1].shape[-1])
      lse = lse if return_lse else lse[..., 0]
    else:
      o32, lse = jnp.concatenate(outs, 0), jnp.concatenate(lses, 0)
    mx = lns = None
    if return_lse and FULL_BUFFERS:  # lanes [lse, max logit without the sink, lse without the sink]
      lse, mx, lns = lse[..., 0], lse[..., 1], lse[..., 2]
    if zero_dropped:  # never-visited rows read as empty rows (o = 0, lse = sink)
      vis = visited_rows(metas, metas[0].qb, h_all, t_all)
      o32 = jnp.where(vis, o32, 0.0)
      vis2 = vis[..., 0]
      lse = jnp.where(vis2, lse, sink[None, :].astype(lse.dtype))
      if mx is not None:
        mx = jnp.where(vis2, mx, tc.NEG_INF)
        lns = jnp.where(vis2, lns, tc.NEG_INF)
    out = o32.astype(q0.dtype)
    from jax.ad_checkpoint import checkpoint_name as _cn  # pylint: disable=import-outside-toplevel

    if residual_name is not None:
      # model use: the residual is the q-dtype output itself (what splash keeps), not the f32 output; the backward's
      # delta = rowsum(dO * O) is then computed from it, as splash does
      out, lse = _cn(out, residual_name), _cn(lse, residual_name)
      if mx is not None:
        # the KD teacher (outside this custom_vjp) reads lns: unnamed, the layer's rematerialization would rerun the
        # whole forward kernel (with its latent gathers) just to rebuild these [T, H] lanes
        mx, lns = _cn(mx, residual_name), _cn(lns, residual_name)
      o_res = out
    else:
      o_res = o32
    ret = (out, lse, mx, lns) if return_lse else out
    if kd is not None:
      lns_res = prev[1][..., 2:3]
      if residual_name is not None:
        lns_res = _cn(lns_res, residual_name)
      return ret + (kl_tot, kd_rows), (q_abs, x, sink, o_res, lse, metas, stages, kd, lns_res)
    return ret, (q_abs, x, sink, o_res, lse, metas, stages)

  def _bwd(res, do):
    return _bwd_kl(res, do)[0]

  def _bwd_kl(res, do):
    """The backward's gradients and the KL sum of the call (0 without KD)."""
    q_abs, x, sink, o32, lse, metas, stages = res[:7]
    kd, lns_res = (res[7], res[8]) if len(res) > 7 else (None, None)
    g_kl = do[4] if kd is not None else None
    if return_lse:
      do = do[0]
    dkd = None
    kd_bdeps = []
    kl_val = jnp.zeros((), jnp.float32)
    s_keys = x.shape[0]
    delta = jnp.sum(do.astype(jnp.float32) * o32.astype(jnp.float32), axis=-1)
    q0 = _q_lead(q_abs)
    t = q0.shape[0]
    tcn = t // len(metas)
    dqs, dls, keyss, rngs, fines = {}, [], [], [], []
    order = list(range(len(metas)))[::-1] if reverse_bwd else list(range(len(metas)))
    gsize = -(-len(order) // scatter_groups)
    dkv = None
    dkv_tok = None  # INPLACE_SCATTER: one-element slice of the latest accumulator (ordering dependency, see below)
    dq_full = None  # FULL_BUFFERS: whole-layer dQ, allocated by the first chunk processed
    dq_hist, dkv_hist = [], []
    dq_tok = None
    if FULL_BUFFERS:  # into the block shape once per layer
      qb0, h_all = metas[0].qb, q0.shape[1]
      nb_all, m_all = t // qb0, qb0 * h_all
      q_blk = _q_map(lambda y: y.reshape(nb_all, m_all, y.shape[-1]), q_abs)
      do_blk = do.reshape(nb_all, m_all, do.shape[-1]).astype(jnp.bfloat16)
      lse_blk = lse.reshape(nb_all, m_all, 1).astype(jnp.float32)
      delta_blk = delta.reshape(nb_all, m_all, 1)
      ratio_blk = None
      if kd is not None and TEACHER_IN_BWD and fuse_bwd_ok():
        # teacher from the backward kernel's probabilities: exp(lse - lse_ns) per row (0 where nothing was selected)
        # (capped below f32 overflow: lse - lse_ns > 80 only when a sink exceeds every selected logit by ~80, where
        # the forward's lse_ns has already underflowed; the cap keeps p * r finite instead of 0 * inf = NaN)
        lns_ok = lns_res > tc.NEG_INF
        ratio_blk = jnp.where(lns_ok, jnp.exp(jnp.minimum(lse_blk - jnp.where(lns_ok, lns_res, 0.0), 80.0)), 0.0)
    # GATHER_SLOTS: the re-gathered staging rotates through INFLIGHT fixed buffers instead of an explicit ordering
    # dependency. Chunk n
    # (processing order) gathers in place into the buffer chunk n - INFLIGHT's backward kernel handed back (the first
    # INFLIGHT chunks allocate them), so that gather depends on that kernel through the buffer itself and at most
    # INFLIGHT staging buffers exist. Needs the backward kernel to be the staging's only reader (a teacher kernel
    # re-reading the staged rows keeps the explicit dependency). The partial-dL rows keep their explicit dependency.
    stage_slots = bool(
        GATHER_SLOTS
        and INFLIGHT
        and FULL_BUFFERS
        and not keep_staging
        and (kd is None or ratio_blk is not None)
        and len({int(m.num_seg_cap) for m in metas}) == 1
    )
    free_stage = {}  # processing index -> staging buffer its backward kernel handed back
    for n_done, i in enumerate(order):
      m = metas[i]
      sl = slice(i * tcn, (i + 1) * tcn)
      if keep_staging:
        staged = stages[i]
      else:
        gidx = staged_indices(m, s_keys)
        if not stage_slots and INFLIGHT and FULL_BUFFERS and n_done >= INFLIGHT:
          gidx = _after(gidx, dq_hist[n_done - INFLIGHT])
        if kd is not None and KD_BWD_GATE and INFLIGHT and FULL_BUFFERS and n_done >= INFLIGHT:
          gidx = _after(gidx, kd_bdeps[n_done - INFLIGHT])
        if INFLIGHT and FULL_BUFFERS and n_done >= INFLIGHT + 1:
          # partial dL rows: chunk n waits for the scatter call that consumed chunk n - INFLIGHT - 1 (bounds the live
          # f32 partials to INFLIGHT + gsize chunks; with one chunk per call that call is chunk n - INFLIGHT - 1's)
          last = ((n_done - INFLIGHT - 1) // gsize) * gsize + gsize - 1
          if last < n_done:
            gidx = _after(gidx, dkv_hist[last])
        slot = free_stage.pop(n_done - INFLIGHT) if stage_slots and n_done >= INFLIGHT else None
        staged = sc_gather(x, gidx, m.num_seg * m.seg, out=slot)
      if FULL_BUFFERS:
        kl_in_kernel = kd is not None and kd_kl_kernel and ratio_blk is not None
        kd_c = _kd_args(kd, i, len(metas)) if kl_in_kernel else None
        dq_full = bwd_staged(
            q_blk,
            staged,
            m,
            lse_blk,
            delta_blk,
            do_blk,
            heads=heads,
            blk_off=i * (tcn // m.qb),
            prev=dq_full,
            blocked=True,
            kd_ratio=ratio_blk,
            dep=dq_tok,
            kd_lq=kd_c[0][0] if kl_in_kernel else None,
            kd_g=jnp.asarray(g_kl, jnp.float32) if kl_in_kernel else None,
            **({"pass_staged": True} if stage_slots else {}),
        )
        if stage_slots:
          free_stage[n_done], dq_full = dq_full[-1], dq_full[:-1]
        teacher_b = dq_full[2] if (ratio_blk is not None and not kl_in_kernel) else None
        kl_out = (dq_full[2], dq_full[3]) if kl_in_kernel else None
        dq, dl = None, dq_full[1]
        dq_full = dq_full[0]
        # the later gathers' ordering dependency: one element of this version of the in-place dQ (the first row of this
        # chunk's first query block), taken before the next chunk's in-place update, so it does not keep an older
        # version of the whole-layer buffer alive
        blk0 = i * (tcn // m.qb)
        dq_tok = _q_lead(dq_full)[blk0 : blk0 + 1, :1, :1]
        dq_hist.append(dq_tok)
        if kl_in_kernel:
          # the KL and its logq gradient came out of the backward kernel (segments past num_seg were not written)
          live = jnp.arange(m.num_seg_cap) < m.num_seg
          dlq_i = jnp.where(live[:, None, None], kl_out[0], 0.0)[None].astype(kd[0].dtype)
          kl_val = kl_val + jnp.sum(jnp.where(live, kl_out[1][:, 0, 0], 0.0))
          if dkd is None:
            dkd = [{}, {}]
          dkd[0][i], dkd[1][i] = dlq_i, jnp.zeros_like(kd_c[1])
          kd_bdeps.append(jax.lax.stop_gradient(dlq_i.astype(jnp.float32)))
        elif kd is not None:  # the chunk's teacher again, from the re-gathered rows; the student's gradient here
          nb_c = tcn // m.qb
          teacher = (
              teacher_b
              if teacher_b is not None
              else kd_teacher_staged(q_blk, staged, lns_res, m, heads=heads, blk_off=i * nb_c)
          )
          kl_i, vjp_fn = jax.vjp(lambda *a, t_=teacher, m_=m: kd_chunk(t_, m_, *a)[0], *_kd_args(kd, i, len(metas)))
          kl_val = kl_val + jax.lax.stop_gradient(jnp.asarray(kl_i, jnp.float32))
          g_i = vjp_fn(jnp.asarray(g_kl, jnp.float32))
          if dkd is None:
            dkd = [None if sh else {} for sh in kd_shared]
          for e, sh in enumerate(kd_shared):
            if sh:
              dkd[e] = g_i[e] if dkd[e] is None else dkd[e] + g_i[e]
            else:
              dkd[e][i] = g_i[e]
          e_dep = next(e for e, sh in enumerate(kd_shared) if not sh)
          kd_bdeps.append(jax.lax.stop_gradient(g_i[e_dep].astype(jnp.float32)))
      else:
        dq, dl = bwd_staged(_q_map(lambda y, sl=sl: y[sl], q_abs), staged, m, lse[sl], delta[sl], do[sl], heads=heads)
      dls.append(dl)
      keyss.append(scatter_rows(m, s_keys))
      rngs.append(block_ranges(m, s_keys))
      fines.append(m.x_ranges_fine)
      dqs[i] = dq
      if len(dls) == gsize or n_done == len(order) - 1:
        # one SparseCore call per group (dKV initialised / written once per call); a group's call overlaps the
        # TensorCore work of the next group, the next call continues from it
        if DET_SCATTER:
          _require_fine_ranges(m)
          if INPLACE_SCATTER:
            if dkv is None:
              nc_ = _num_sc_cores()
              dkv = jnp.zeros((-(-s_keys // (2048 * nc_)) * 2048 * nc_, dls[0].shape[1]), jnp.float32)
            dkv = sc_scatter_add_det_inplace(dls, keyss, fines, dkv, deps=() if dkv_tok is None else (dkv_tok,))
            # the ordering dependency is a one-element slice taken before the next in-place call, so keeping it
            # alive does not keep this version of the accumulator alive
            dkv_tok = dkv[:1, :1]
          else:
            dkv = sc_scatter_add_det(dls, keyss, fines, s_keys, init=dkv)
        else:
          dkv = sc_scatter_add_multi(dls, keyss, s_keys, seg=m.seg, ranges=rngs, init=dkv)
        dls, keyss, rngs, fines = [], [], [], []
        dkv_hist.append(dkv_tok if (DET_SCATTER and INPLACE_SCATTER) else dkv)
      else:
        dkv_hist.append(None)
    split = _is_split(q_abs)
    if FULL_BUFFERS:
      dq = tuple(d.reshape(y.shape) for d, y in zip(dq_full, q_abs)) if split else dq_full.reshape(q_abs.shape)
    elif split:
      dq = tuple(jnp.concatenate([dqs[i][e] for i in range(len(metas))], 0) for e in range(2))
    else:
      dq = jnp.concatenate([dqs[i] for i in range(len(metas))], 0)
    if zero_dropped:
      vis = visited_rows(metas, metas[0].qb, q0.shape[1], t)
      dq = _q_map(lambda d: jnp.where(vis, d, 0), dq)
    dkv = dkv[:s_keys]
    dsink = tc.sink_grad(sink, lse, delta)
    grads = (
        tuple(d.astype(y.dtype) for d, y in zip(dq, q_abs)) if split else dq.astype(q_abs.dtype),
        dkv[:, :512].astype(c_dtype(x)),
        dkv[:, 512:576].astype(c_dtype(x)),
        dsink.astype(sink.dtype),
        None,
    )
    if kd is not None:
      n = len(metas)
      grads = grads + tuple(
          (dkd[e] if sh else jnp.concatenate([dkd[e][i] for i in range(n)], 0)).astype(kd[e].dtype)
          for e, sh in enumerate(kd_shared)
      )
    return grads, kl_val

  f.defvjp(_fwd, _bwd)
  if kd_bwd_only and kd_chunk is None:
    raise ValueError("make_sparse_mla_v4: kd_bwd_only needs kd_chunk")
  if kd_kl_kernel and (kd_chunk is None or tuple(kd_shared) != (False, False)):
    # the cached-student form only: kd = (logq [n_chunks, cap, QB, SEG], rows [n_chunks]) and kd_chunk = its KL
    raise ValueError("make_sparse_mla_v4: kd_kl_kernel needs kd_chunk with the cached student (kd_shared=(False, False))")
  if kd_chunk is not None:
    if not (return_lse and FULL_BUFFERS):
      raise ValueError("make_sparse_mla_v4: kd_chunk needs return_lse and FULL_BUFFERS")

    if not any(not sh for sh in kd_shared):
      raise ValueError("make_sparse_mla_v4: kd_shared needs at least one per-chunk KD input")

    if kd_bwd_only:

      @jax.custom_vjp
      def fkb(q_abs, c, k_pe, sink, metas, probe, *kd):
        del probe
        return _fwd(q_abs, c, k_pe, sink, metas, kd)[0]

      def fkb_fwd(q_abs, c, k_pe, sink, metas, probe, *kd):
        del probe
        return _fwd(q_abs, c, k_pe, sink, metas, kd)

      def fkb_bwd(res, do):
        grads, kl_val = _bwd_kl(res, do)
        return grads[:5] + (kl_val,) + grads[5:]

      fkb.defvjp(fkb_fwd, fkb_bwd)

      def gkb(q_abs, c, k_pe, sink, metas, probe, *kd):
        if len(kd) != len(kd_shared):
          raise ValueError(f"make_sparse_mla_v4: {len(kd)} KD inputs for {len(kd_shared)} kd_shared flags")
        out, lse, mx, lns, kl, _ = fkb(q_abs, c, k_pe, sink, metas, jnp.asarray(probe, jnp.float32), *kd)
        sg = jax.lax.stop_gradient
        return out, sg(lse), sg(mx), sg(lns), kl

      return gkb

    @jax.custom_vjp
    def fk(q_abs, c, k_pe, sink, metas, *kd):
      return _fwd(q_abs, c, k_pe, sink, metas, kd)[0]

    fk.defvjp(lambda q_abs, c, k_pe, sink, metas, *kd: _fwd(q_abs, c, k_pe, sink, metas, kd), _bwd)

    def gk(q_abs, c, k_pe, sink, metas, *kd):
      if len(kd) != len(kd_shared):
        raise ValueError(f"make_sparse_mla_v4: {len(kd)} KD inputs for {len(kd_shared)} kd_shared flags")
      out, lse, mx, lns, kl, rows = fk(q_abs, c, k_pe, sink, metas, *kd)
      sg = jax.lax.stop_gradient
      return out, sg(lse), sg(mx), sg(lns), kl, sg(rows)

    return gk
  if not return_lse:
    return f

  def g(q_abs, c, k_pe, sink, metas):
    # the statistics carry no gradient (_bwd reads only the output's cotangent); stop_gradient makes that explicit, so
    # a caller differentiating through them gets zeros by construction instead of a silently dropped cotangent
    out, lse, mx, lns = f(q_abs, c, k_pe, sink, metas)
    return out, jax.lax.stop_gradient(lse), jax.lax.stop_gradient(mx), jax.lax.stop_gradient(lns)

  return g


def c_dtype(_):
  return jnp.bfloat16


# ------------------------------------------------------------------------------------------------ block-loop TC forward
def _fwd_blk_kernel(
    first_ref,
    nseg_ref,
    ns_ref,
    umem_ref,
    q_ref,
    qpe_ref,
    sink_ref,
    st_hbm,
    o_ref,
    lse_ref,
    stage,
    m_sc,
    l_sc,
    acc,
    sem,
    *,
    seg,
    heads,
):
  """Grid over query blocks; the block's segments are a dynamic inner loop (one grid step per block, not per
  segment: a grid step costs ~0.7 us of fixed work). Staged rows of a block are contiguous, one DMA per segment,
  next segment prefetched."""
  del qpe_ref
  b = pl.program_id(0)
  f = first_ref[b]
  n = jnp.clip(ns_ref[0] - f, 0, nseg_ref[b])  # segments past the capacity were never gathered
  m_rows = q_ref.shape[1]
  m_sc[...], l_sc[...] = _init_ml(sink_ref[...])
  acc[...] = jnp.zeros_like(acc)

  def dma(j, slot):
    return pltpu.make_async_copy(st_hbm.at[pl.ds(pl.multiple_of((f + j) * seg, 8), seg), :], stage.at[slot], sem.at[slot])

  @pl.when(n > 0)
  def _():
    dma(0, 0).start()

  q = q_ref[0]

  def body(j, carry):
    slot = j % 2

    @pl.when(j + 1 < n)
    def _():
      dma(j + 1, 1 - slot).start()

    dma(j, slot).wait()
    w = stage[slot]
    c_lo, c_hi, kpe = tc._split3(w[:, : tc.W])  # pylint: disable=protected-access
    lat = jnp.concatenate([c_lo, c_hi, kpe], axis=1)
    z = tc._nt(q, lat)  # pylint: disable=protected-access
    z = _add_bias(z, _mask_bias(umem_ref[j], m_rows // heads, seg), heads)
    m_prev = m_sc[...]
    m_new = jnp.maximum(m_prev, jnp.max(z, axis=1, keepdims=True))
    alpha = jnp.exp(m_prev - m_new)
    p = jnp.exp(z - m_new)
    l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
    acc[...] = alpha * acc[...] + tc._nn(p.astype(tc._mm()), lat[:, : 2 * tc.DV_HALF])  # pylint: disable=protected-access
    m_sc[...] = m_new
    return carry

  jax.lax.fori_loop(0, n, body, 0)
  o, lse = _finish(acc[...], l_sc[...], m_sc[...])
  o_ref[0] = o.astype(o_ref.dtype)
  lse_ref[0] = lse


def fwd_staged_blk(q_abs, staged, sink, meta: meta_lib.UnionMeta, *, heads, out_f32=False, interpret=False):
  """Block-loop variant of fwd_staged (same inputs / outputs)."""
  t, h, c = q_abs.shape
  qb, seg = meta.qb, meta.seg
  nb, m_rows = t // qb, qb * h
  nc = meta.ukey.shape[1]
  q = q_abs.reshape(nb, m_rows, c)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q_abs.dtype
  nseg_b = jnp.maximum((meta.usize + seg - 1) // seg, 1).astype(jnp.int32)
  first = (jnp.cumsum(nseg_b) - nseg_b).astype(jnp.int32)
  blk = lambda b, f_, n_, ns: (b, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=3,
      grid=(nb,),
      in_specs=[
          pl.BlockSpec((None, nc, 1, seg), lambda b, f_, n_, ns: (b, 0, 0, 0)),
          pl.BlockSpec((1, m_rows, 576), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * tc.DV_HALF), blk), pl.BlockSpec((1, m_rows, 1), blk)],
      scratch_shapes=[
          pltpu.VMEM((2, seg, W4), jnp.uint32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 2 * tc.DV_HALF), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
  )
  kern = functools.partial(_fwd_blk_kernel, seg=seg, heads=h)
  o, lse = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 2 * tc.DV_HALF), out_dtype),
          jax.ShapeDtypeStruct((nb, m_rows, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=63 * 2**20),
      interpret=interpret,
      name="dsa_sparse_mla_fwd_staged_blk",
  )(first, nseg_b, meta.num_seg.reshape(1), meta.umem, q, q[..., 512:], sink_rows, staged)
  return o.reshape(t, h, 2 * tc.DV_HALF), lse.reshape(t, h)


# ------------------------------------------------------------------------------------------------ fast chunk metadata
def _tie_kernel(idx_ref, dep_ref, out_ref):
  del idx_ref, dep_ref, out_ref  # nothing to do: out aliases idx; dep is only an operand


def _after(idx, dep):
  """idx with a data dependency on dep (any array): orders the consumer of idx after dep's producer; idx comes back
  unchanged. On TPU idx goes through an empty Mosaic call that aliases it in place (no copy, no compute) and takes one
  element of dep as an extra operand: XLA cannot see through a custom call, so the dependency survives every pass and
  reaches the scheduler (an optimization barrier keeps the values but is expanded before scheduling)."""
  # one element by a static index: reshape(-1)[0] made XLA copy the whole (tiled) buffer into a flat array first
  d = dep[(0,) * dep.ndim].reshape(1)

  def tie(i_, d_):
    return pl.pallas_call(
        _tie_kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct(i_.shape, i_.dtype),
        input_output_aliases={0: 0},
        name="dsa_after_tie",
    )(i_, d_)

  def plain(i_, d_):  # CPU / interpret runs: no scheduling to constrain, values unchanged
    return jax.lax.optimization_barrier((i_, d_))[0]

  # chosen by the lowering target (an offline TPU compile on a CPU host still gets the Mosaic call)
  return jax.lax.platform_dependent(idx, d, tpu=tie, default=plain)


# backward with KD: chunk n's re-gather also waits for chunk n - INFLIGHT's KL gradient (bounds the live KD
# intermediates); off (dsa_kd_bwd_gate=false): only the dQ / partial-dL gates order the gathers. Single layer, CP = 1,
# 64K, backward-only shared-student KD: S layer with KD 172.3 -> 167.3 ms, bitwise (the gate only orders the gathers)
KD_BWD_GATE = True
GATHER_SLOTS = False  # dsa_bwd_gather_slots: backward staging in INFLIGHT fixed rotating buffers (see _bwd_kl)
FWD_GATHER_SLOTS = False  # dsa_fwd_gather_slots: forward staging in INFLIGHT fixed rotating buffers (see _fwd)
INFLIGHT = int(
    __import__("os").environ.get("DSA_INFLIGHT", 2)
)  # max chunks whose staging / dL partials are alive (0: no limit)
BITONIC_META = True  # union sorts as Pallas bitonic networks (merge of the sorted top-k runs + compaction sort)
FULL_BUFFERS = bool(
    int(__import__("os").environ.get("DSA_FULL_BUFFERS", 1))
)  # chunks write whole-layer o / lse / dQ in place
# capacity overflow without replay: rows of never-visited query blocks get o = 0 / lse = sink / dQ = 0 (a select
# fused into the dtype conversion; bitwise no-op without overflow)
KEEP_EVERY_BLOCK = True  # capacity overflow: every query block keeps >= 1 segment (see chunk_metas_fast)
ZERO_DROPPED = False  # superseded by KEEP_EVERY_BLOCK (kept for tables built without it)
DQ_OUT_IN_Q_DTYPE = True  # backward writes dQ in q dtype from its f32 VMEM accumulator (no separate convert pass)
HIST_EDGES = __import__("os").environ.get(
    "DSA_HIST_EDGES", "auto"
)  # edge positions by histogram: 'auto' = long sequences only
HIST_EDGES_MAX_BLOCKS = 1024  # 'auto' histogram edges only up to this many query blocks per device (see chunk_metas_fast)
UNION_KERNEL = bool(int(__import__("os").environ.get("DSA_UNION_KERNEL", 1)))  # merge + run-OR + compaction fused
COMPACT_NET = bool(int(__import__("os").environ.get("DSA_COMPACT_NET", 1)))  # union compaction by shift network, not sort
POS_COMPACT = bool(int(__import__("os").environ.get("DSA_POS_COMPACT", 1)))  # QB > 16: sort (key, position), gather bits
BITONIC_STEP_ELEMS = int(__import__("os").environ.get("DSA_BITONIC_ELEMS", 65536))  # elements per grid step


# Debug only: verify the selection's data preconditions on the host every step (a device-to-host copy of idx / valid
# per call; raises ValueError naming the first offending row). Off in production.
DEBUG_CHECKS = bool(int(__import__("os").environ.get("DSA_DEBUG_CHECKS", 0)))


def selection_errors(idx, valid, num_keys: int) -> list[str]:
  """Host check of the union metadata's input contract, per query row: valid indices in [0, num_keys), valid entries
  first (invalid only at the tail), valid indices strictly ascending (so no duplicates: a duplicate would make a run
  of equal keys longer than QB and drop membership bits). Returns one message per violated rule."""
  idx, valid = np.asarray(idx), np.asarray(valid, bool)
  errs = []

  def first(bad, what):
    rows = np.nonzero(bad.reshape(bad.shape[0], -1).any(axis=1))[0]
    if rows.size:
      errs.append(
          f"{what}: {rows.size} rows, first row {int(rows[0])}: idx {idx[rows[0]][:16].tolist()} valid "
          f"{valid[rows[0]][:16].astype(int).tolist()}"
      )

  first(valid & ((idx < 0) | (idx >= num_keys)), f"index out of [0, {num_keys})")
  first(valid[:, 1:] & ~valid[:, :-1], "valid entry after an invalid one")
  first(valid[:, 1:] & (idx[:, 1:] <= idx[:, :-1]), "valid indices not strictly ascending (or duplicated)")
  return errs


def _debug_check_selection(idx, valid, num_keys):
  def cb(i, v):
    errs = selection_errors(i, v, num_keys)
    if errs:
      raise ValueError("DSA selection breaks the metadata contract: " + "; ".join(errs))

  jax.debug.callback(cb, idx, valid)


def _union_core_fast(idx, valid, num_keys, qb, seg):
  """union_core with the packed single-key compaction sort (needs num_keys < 65535 and qb <= 16; else falls back)."""
  if DEBUG_CHECKS:
    _debug_check_selection(idx, valid, num_keys)
  # 256K keys or QB > 16: compaction key + membership do not fit one 32-bit word -> key / value network
  wide = num_keys >= 0xFFFF or qb > 16
  if qb > 32 or (wide and not BITONIC_META) or ((num_keys + 1) << max(1, (qb - 1).bit_length())) >= 2**31:
    return meta_lib.union_core(idx, valid, num_keys, qb, seg)
  t, k = idx.shape
  nb, n = t // qb, qb * k
  r_bits = max(1, (qb - 1).bit_length())
  key = jnp.where(valid, idx, num_keys).astype(jnp.int32).reshape(nb, qb, k)
  r = jnp.broadcast_to(jnp.arange(qb, dtype=jnp.int32)[None, :, None], key.shape)
  use_bitonic = BITONIC_META and n & (n - 1) == 0 and n >= 1024 and k & (k - 1) == 0
  g = 1
  while use_bitonic and g * n < BITONIC_STEP_ELEMS and nb % (2 * g) == 0:
    g *= 2
  # each query's run is ascending (top-k indices come sorted, invalid entries at the tail -> num_keys stays ascending)
  packed = ((key << r_bits) | r).reshape(nb, n)
  if UNION_KERNEL and use_bitonic:  # merge + run-OR + compaction in one Pallas kernel (row stays in VMEM)
    ukey, umem = _bt.union_rows(packed, k, r_bits=r_bits, qb=qb, num_keys=num_keys, empty=meta_lib.BIG, g=g)
    usize = jnp.sum(ukey < num_keys, axis=1).astype(jnp.int32)
    nc = -(-n // seg) + 2
    pad = nc * seg - n
    ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=meta_lib.BIG).reshape(nb, nc, seg)
    umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
    return ukey, umem, usize
  if use_bitonic:
    packed = _bt.merge_sorted_runs(packed, k, g=g)
  else:
    packed = jnp.sort(packed, axis=-1)
  skey = packed >> r_bits
  bit = jnp.left_shift(1, packed & ((1 << r_bits) - 1)).astype(jnp.int32)
  is_new = jnp.concatenate([jnp.ones((nb, 1), bool), skey[:, 1:] != skey[:, :-1]], axis=1) & (skey < num_keys)
  mem = bit  # suffix-OR inside each run of equal keys by doubling: after step s, mem[i] = OR over [i, i + 2s) of the run
  step = 1
  while step < qb:
    sk = jnp.pad(skey[:, step:], ((0, 0), (0, step)), constant_values=-1)
    mm = jnp.pad(mem[:, step:], ((0, 0), (0, step)))
    mem = mem | jnp.where(sk == skey, mm, 0)
    step *= 2
  if COMPACT_NET and use_bitonic:
    # stable compaction (prefix count + log2(n) shift stages) instead of a sort: any QB <= 32, any key width
    ukey, umem = _bt.compact_rows(skey, mem, is_new, empty=meta_lib.BIG, g=g)
    usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
    nc = -(-n // seg) + 2
    pad = nc * seg - n
    ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=meta_lib.BIG).reshape(nb, nc, seg)
    umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
    return ukey, umem, usize
  if wide and POS_COMPACT and num_keys < 0xFFFF and n <= 65536 and use_bitonic:
    # QB > 16: membership no longer fits next to the key; sort (key, position) as one word, then gather the bits
    flip = jnp.uint32(0x80000000)
    pos = jnp.broadcast_to(jnp.arange(n, dtype=jnp.uint32)[None, :], (nb, n))
    pk = (jnp.where(is_new, skey, 0xFFFF).astype(jnp.uint32) << 16) | pos
    pk = (
        jax.lax.bitcast_convert_type(_bt.sort_rows(jax.lax.bitcast_convert_type(pk ^ flip, jnp.int32), g=g), jnp.uint32)
        ^ flip
    )
    ukey = (pk >> 16).astype(jnp.int32)
    ukey = jnp.where(ukey == 0xFFFF, meta_lib.BIG, ukey)
    umem = jnp.take_along_axis(mem, (pk & 0xFFFF).astype(jnp.int32), axis=1)
    umem = jnp.where(ukey < num_keys, umem, 0)
    usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
    nc = -(-n // seg) + 2
    pad = nc * seg - n
    ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=meta_lib.BIG).reshape(nb, nc, seg)
    umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
    return ukey, umem, usize
  if wide:
    ck = jnp.where(is_new, skey, meta_lib.BIG)
    cv = jnp.where(is_new, mem, 0)
    if use_bitonic:
      ukey, umem = _bt.sort_kv_rows(ck, cv, g=g)
    else:
      ukey, umem = jax.lax.sort((ck, cv), dimension=1, num_keys=1)
    umem = jnp.where(ukey < num_keys, umem, 0)
    usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
    nc = -(-n // seg) + 2
    pad = nc * seg - n
    ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=meta_lib.BIG).reshape(nb, nc, seg)
    umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
    return ukey, umem, usize
  pk = (jnp.where(is_new, skey, 0xFFFF).astype(jnp.uint32) << 16) | mem.astype(jnp.uint32)
  if use_bitonic:  # signed int32 order of (v ^ 0x80000000) == unsigned order of v
    flip = jnp.uint32(0x80000000)
    pk = jax.lax.bitcast_convert_type(pk ^ flip, jnp.int32)
    pk = jax.lax.bitcast_convert_type(_bt.sort_rows(pk, g=g), jnp.uint32) ^ flip
  else:
    pk = jnp.sort(pk, axis=-1)
  ukey = (pk >> 16).astype(jnp.int32)
  ukey = jnp.where(ukey == 0xFFFF, meta_lib.BIG, ukey)
  umem = jnp.where(ukey < num_keys, (pk & 0xFFFF).astype(jnp.int32), 0)
  usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
  nc = -(-n // seg) + 2
  pad = nc * seg - n
  ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=meta_lib.BIG).reshape(nb, nc, seg)
  umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
  return ukey, umem, usize


# SMEM the kernels' scalar-prefetched arrays may take (XLA leaves a called kernel about 0.6 of the 1 MiB; tokamax splash
# uses the same bound for its prefetched schedule)
_MAX_SCALAR_PREFETCH_BYTES = 576 * 1024


def chunk_metas_fast(
    idx,
    valid,
    num_keys,
    heads,
    *,
    num_chunks,
    seg=512,
    cap_frac=None,
    qb=None,
    key_tile=2048,
    return_need=False,
    cap=None,
    keep_every_block=None,
):
  """Same metadata as chunk_metas(precompute_all=True), built once globally and sliced per chunk: one segment table,
  one take per per-segment array, then num_chunks dynamic slices (instead of num_chunks small tables)."""
  t = idx.shape[0]
  qb = qb or 256 // heads
  meta_lib.require(
      idx.ndim == 2 and valid.shape == idx.shape,
      f"chunk_metas_fast: idx {idx.shape} and valid {valid.shape} must both be [queries, top-k]",
  )
  meta_lib.require(
      num_chunks >= 1 and t % (qb * num_chunks) == 0,
      f"chunk_metas_fast: {t} queries must split into {num_chunks} chunks of whole {qb}-query blocks",
  )
  meta_lib.require(seg % 128 == 0, f"chunk_metas_fast: segment length {seg} must be a multiple of 128 lanes")
  nb = t // qb
  nb_c = nb // num_chunks
  ukey, umem, usize = _union_core_fast(idx, valid, num_keys, qb, seg)
  nc = ukey.shape[1]
  if cap is None:  # static segment capacity per chunk (multiple of 8)
    cap = max(8, -(-int(nb_c * cap_frac) // 8) * 8)
  meta_lib.require(
      4 * cap * 4 <= _MAX_SCALAR_PREFETCH_BYTES,
      f"chunk_metas_fast: capacity {cap} segments: the kernels' scalar-prefetched segment table (4 int32"
      f" arrays of cap) exceeds {_MAX_SCALAR_PREFETCH_BYTES} bytes of SMEM; use more query chunks",
  )
  nseg_full = jnp.maximum((usize + seg - 1) // seg, 1).astype(jnp.int32)
  cum_full = jnp.cumsum(nseg_full)
  if KEEP_EVERY_BLOCK if keep_every_block is None else keep_every_block:
    # capacity overflow: every block keeps its first segment, the remaining capacity goes to the blocks' further
    # segments in block order (a block past it attends to the first keys of its union). Every block is then visited
    # and writes its o / lse / dQ rows; without overflow nothing changes.
    if cap < nb_c:
      raise ValueError(f"chunk_metas_fast: capacity {cap} segments below the {nb_c} query blocks of a chunk")
    ext = (nseg_full - 1).reshape(num_chunks, nb_c)
    kept = jnp.clip((cap - nb_c) - (jnp.cumsum(ext, axis=1) - ext), 0, ext)
    nseg_b = (1 + kept).reshape(-1).astype(jnp.int32)
  else:
    nseg_b = nseg_full
  cum = jnp.cumsum(nseg_b)
  first_b = (cum - nseg_b).astype(jnp.int32)
  kept_slots = nseg_b * seg  # union slots of each block that are staged
  cap_g = num_chunks * cap + cap  # slack so every chunk's static-length slice stays in range
  s_ids = jnp.arange(cap_g, dtype=jnp.int32)
  grp = jnp.minimum(jnp.searchsorted(cum, s_ids, side="right"), nb - 1).astype(jnp.int32)
  j = s_ids - first_b[grp]
  real = s_ids < cum[-1]
  j = jnp.where(real, j, 0)
  start = (j * seg).astype(jnp.int32)
  count = jnp.where(real, jnp.clip(usize[grp] - j * seg, 0, seg), 0).astype(jnp.int32)
  chunk_idx = grp * nc + j
  rows = jnp.take(ukey.reshape(nb * nc, seg), chunk_idx, axis=0)  # [cap_g, seg]
  mem = jnp.take(umem.reshape(nb * nc, 1, seg), chunk_idx, axis=0)  # [cap_g, 1, seg]
  live_slot = real[:, None] & (rows >= 0) & (rows < num_keys)
  keys_g = jnp.where(live_slot, rows, meta_lib.BIG)
  scatter = (jnp.arange(cap * seg, dtype=jnp.int32).reshape(cap, seg) * 104729) % num_keys
  # per-block positions of the key boundaries inside the block's union, at sub-tile granularity (once, globally);
  # the coarse (key-tile) bounds are every nsub-th of them
  ncores, nsub = _cores(2), 16
  try:
    _sc = pltpu.get_tpu_info().sparse_core
    ncores, nsub = _cores(_sc.num_cores), _sc.num_subcores
  except ValueError:  # no TPU (CPU tests): the v7x defaults
    pass
  sub_keys = key_tile // nsub
  s_pad = -(-num_keys // (key_tile * ncores)) * key_tile * ncores
  edges = jnp.arange(s_pad // sub_keys + 1, dtype=jnp.int32) * sub_keys
  # positions = exclusive prefix sum of a per-block histogram of key sub-tiles (one scatter-add pass). 'auto': long
  # rows with few query blocks per device only. The scatter grows with the block count: 256K at CP 16 (512 blocks of
  # 32) is 6.8 -> 6.3 ms faster, but one device holding all 128K queries (4096 blocks) took 432 ms against 37 ms at
  # 64K on the searchsorted path; same output either way.
  if (num_keys >= 131072 and nb <= HIST_EDGES_MAX_BLOCKS) if HIST_EDGES == "auto" else bool(int(HIST_EDGES)):
    n_e = edges.shape[0]
    bkt = jnp.minimum(ukey.reshape(nb, -1)[:, : -2 * seg] // sub_keys, n_e - 1)  # padding (BIG) -> last bucket
    cnt = jax.vmap(lambda bb: jnp.zeros((n_e,), jnp.int32).at[bb].add(1))(bkt)
    pos_f = jnp.concatenate([jnp.zeros((nb, 1), jnp.int32), jnp.cumsum(cnt, axis=1)[:, :-1]], axis=1)
  else:
    pos_f = jax.vmap(lambda rr: jnp.searchsorted(rr, edges, side="left", method="scan_unrolled"))(
        ukey.reshape(nb, -1)[:, : -2 * seg]
    ).astype(
        jnp.int32
    )  # [nb, E+1]
  pos = pos_f[:, ::nsub]
  metas, over = [], []
  for c in range(num_chunks):
    b0 = c * nb_c
    lo = first_b[b0]
    hi = cum[b0 + nb_c - 1]
    n_c = hi - lo
    sl = lambda x: jax.lax.dynamic_slice_in_dim(x, lo, cap, axis=0)  # noqa: E731  pylint: disable=cell-var-from-loop,unnecessary-lambda-assignment
    # on an overflow (n_c > cap, or the global table too short) the slice start is clamped and its slots may belong
    # to other chunks: only slots that really are this chunk's stay live, and the block id is kept inside the
    # chunk, so the kernels never address a block outside it (an out-of-chunk block halted the core)
    live = (jnp.arange(cap) < n_c) & (lo + jnp.arange(cap) < cap_g) & (lo + cap <= cap_g)
    g_c = jnp.clip(jnp.where(live, sl(grp) - b0, nb_c - 1), 0, nb_c - 1).astype(jnp.int32)
    st_c = jnp.where(live, sl(start), 0)
    ct_c = jnp.where(live, sl(count), 0)
    rows_c = sl(rows)
    # indices outside [0, num_keys) never reach the SparseCore gather (bounds checks are off there)
    x_rows = jnp.where(live[:, None] & (rows_c >= 0) & (rows_c < num_keys), rows_c, scatter).reshape(-1)
    # ... and their slots select nothing (membership 0), so no query attends to the stand-in row
    x_mem = jnp.where(live[:, None, None] & ((rows_c >= 0) & (rows_c < num_keys))[:, None, :], sl(mem), 0)
    x_keys = jnp.where(live[:, None], sl(keys_g), meta_lib.BIG).reshape(-1)
    fb = first_b[b0 : b0 + nb_c] - lo
    in_cap = (fb < cap) & (lo + cap <= cap_g)  # a clamped slice: no scatter ranges (its rows are not this block's)
    rng = (fb * seg)[:, None] + jnp.minimum(pos[b0 : b0 + nb_c], kept_slots[b0 : b0 + nb_c, None])
    rng = jnp.where(in_cap[:, None], jnp.minimum(rng, jnp.minimum(n_c, cap) * seg), 0).T  # [T+1, nb_c]
    m = meta_lib.UnionMeta(
        ukey=ukey[b0 : b0 + nb_c],
        umem=umem[b0 : b0 + nb_c],
        usize=usize[b0 : b0 + nb_c],
        seg_group=g_c,
        seg_part=jnp.zeros((cap,), jnp.int32),
        seg_start=st_c,
        seg_count=ct_c,
        num_seg=jnp.minimum(n_c, cap).astype(jnp.int32),
        qb=qb,
        seg=seg,
        num_seg_cap=cap,
        num_parts=1,
        part_size=-(-num_keys // 8) * 8,
        num_keys=num_keys,
        x_rows=x_rows,
        x_mem=x_mem,
        x_keys=x_keys,
        x_ranges=rng,
        x_ranges_fine=jnp.where(
            in_cap[:, None],
            jnp.minimum(
                (fb * seg)[:, None] + jnp.minimum(pos_f[b0 : b0 + nb_c], kept_slots[b0 : b0 + nb_c, None]),
                jnp.minimum(n_c, cap) * seg,
            ),
            0,
        ).T,
    )
    metas.append(m)
    # overflow: the chunk's full unions need more than the capacity (with KEEP_EVERY_BLOCK the table itself fits)
    over.append(cum_full[b0 + nb_c - 1] - (cum_full[b0] - nseg_full[b0]) > cap)
  if return_need:  # segments the fullest chunk needs: lets the caller pick (or replay with) a capacity that fits
    need = jnp.max(
        jnp.stack([cum_full[c * nb_c + nb_c - 1] - (cum_full[c * nb_c] - nseg_full[c * nb_c]) for c in range(num_chunks)])
    )
    return metas, jnp.stack(over), need.astype(jnp.int32)
  return metas, jnp.stack(over)


def capacity_buckets(nb_c, avg_seg_per_block, fracs=(1.8, 2.5, 3.5)):
  """Static per-chunk segment capacities to compile for (one program each), smallest first."""
  return [max(8, -(-int(nb_c * avg_seg_per_block * f) // 8) * 8) for f in fracs]


def pick_capacity(need, caps):
  """Smallest compiled capacity that holds `need` segments (host int), or None: no program fits, replay can't help."""
  for c in caps:
    if need <= c:
      return c
  return None


# ------------------------------------------------------------------------------------------------ deterministic scatter-add
DET_SCATTER = True


def _require_fine_ranges(m: meta_lib.UnionMeta):
  """DET_SCATTER needs the sub-tile scatter ranges (chunk_metas_fast builds them); no silent fallback to the
  non-deterministic scatter-add."""
  meta_lib.require(
      m.x_ranges_fine is not None,
      "deterministic dKV scatter-add (DET_SCATTER) needs x_ranges_fine: build the tables with"
      " chunk_metas_fast, or set DET_SCATTER = False to accept the non-deterministic scatter-add",
  )


def fine_ranges(ukey, first_b, lo, nb_c, n_c, cap, seg, num_keys, key_tile=2048):
  """[S_pad/sub + 1, nb_c] absolute staged-row bounds of every block at sub-tile (key_tile / nsub keys) granularity."""
  sc_info = None
  try:
    sc_info = pltpu.get_tpu_info().sparse_core
  except ValueError:  # no TPU (CPU tests): the v7x defaults
    pass
  ncores = _cores(sc_info.num_cores if sc_info else 2)
  nsub = sc_info.num_subcores if sc_info else 16
  sub = key_tile // nsub
  s_pad = -(-num_keys // (key_tile * ncores)) * key_tile * ncores
  edges = jnp.arange(s_pad // sub + 1, dtype=jnp.int32) * sub
  pos = jax.vmap(lambda rr: jnp.searchsorted(rr, edges, side="left"))(ukey.reshape(ukey.shape[0], -1)).astype(jnp.int32)
  fb = first_b - lo
  rng = (fb * seg)[:, None] + pos
  return jnp.where((fb < cap)[:, None], jnp.minimum(rng, jnp.minimum(n_c, cap) * seg), 0).T


def sc_scatter_add_det(dls, keyss, rngs, num_keys, *, key_tile=2048, rows_per_desc=16, nbuf=2, init=None):
  """Deterministic dKV scatter-add: subcore s of a key tile owns keys [k0 + s*sub, k0 + (s+1)*sub) and walks every
  query block of every input in a fixed order, so each key's partial rows are added by one subcore in block order
  (the per-block drain makes successive blocks' add-DMAs complete in order). rngs: fine_ranges per input."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  n_in = len(dls)
  dl = dls[0]
  d = dl.shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes, ncores, nsub = sc.num_lanes, _cores(sc.num_cores), sc.num_subcores
  sub_keys = key_tile // nsub
  s_pad = -(-num_keys // (key_tile * ncores)) * key_tile * ncores
  t = s_pad // key_tile
  rpd = rows_per_desc
  r_pad = -(-max(r.shape[1] for r in rngs) // lanes) * lanes
  bnd = jnp.stack([jnp.pad(r, ((0, 0), (0, r_pad - r.shape[1]))) for r in rngs])  # [n_in, E+1, R_pad]
  bnd = bnd.reshape(n_in, bnd.shape[1], 1, r_pad)
  mesh = plsc.VectorSubcoreMesh(num_cores=ncores, num_subcores=nsub, core_axis_name="core", subcore_axis_name="subcore")

  def kernel(bnd_hbm, *rest):
    idx_refs, x_refs, rest = rest[:n_in], rest[n_in : 2 * n_in], rest[2 * n_in :]
    if init is not None:
      init_hbm, o_hbm, bnd_s, buf, iv, lv, zb, shared, lsem, ssem = rest
    else:
      o_hbm, bnd_s, buf, iv, lv, zb, shared, lsem, ssem = rest
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    @pl.loop(0, lanes)
    def _(r):
      @pl.loop(0, d, step=lanes)
      def _(c):
        zb[r, pl.ds(c, lanes)] = jnp.zeros((lanes,), jnp.float32)

    def sc_d(b):  # add-DMA of buffer b; one semaphore per buffer: its reuse waits for its own scatter
      return pltpu.make_async_copy(buf.at[b], shared.at[lv.at[b]], ssem.at[b])

    @pl.loop(0, t // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      if init is not None:
        pltpu.sync_copy(init_hbm.at[pl.ds(k0 + my0, sub_keys)], shared.at[pl.ds(my0, sub_keys)])
      else:

        @pl.loop(0, sub_keys // lanes)
        def _(z):
          pltpu.sync_copy(zb, shared.at[pl.ds(my0 + z * lanes, lanes)])

      e = tile * nsub + sub
      for inp in range(n_in):
        x_cur, i_cur = x_refs[inp], idx_refs[inp]

        def ld(r0, b, x_cur=x_cur, i_cur=i_cur):
          return (
              pltpu.make_async_copy(x_cur.at[pl.ds(r0, rpd)], buf.at[b], lsem.at[b]),
              pltpu.make_async_copy(i_cur.at[pl.ds(r0, rpd)], iv.at[b], lsem.at[b]),
          )

        pltpu.sync_copy(bnd_hbm.at[inp, e], bnd_s.at[0])
        pltpu.sync_copy(bnd_hbm.at[inp, e + 1], bnd_s.at[1])

        def seg_body(lo, hi, ld=ld):
          loa = (lo // 8) * 8
          nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)

          @pl.when(nch > 0)
          def _():
            for c_ in ld(pl.multiple_of(loa, 8), 0):
              c_.start()

          def ch_body(k, carry):
            b = k % nbuf
            r0 = pl.multiple_of(loa + k * rpd, 8)
            for c_ in ld(r0, b):
              c_.wait()
            for q in range(rpd // lanes):
              rid = r0 + q * lanes + jax.lax.iota(jnp.int32, lanes)
              lv[b, pl.ds(q * lanes, lanes)] = jnp.where(
                  (rid >= lo) & (rid < hi), iv[b, pl.ds(q * lanes, lanes)] - k0, key_tile + jax.lax.iota(jnp.int32, lanes)
              )
            sc_d(b).start(add=True)

            @pl.when(k + 1 < nch)
            def _():
              @pl.when(k + 1 >= nbuf)
              def _():  # buffer (k + 1) % nbuf (and its lv) is reused: its previous scatter must be done
                sc_d((k + 1) % nbuf).wait()

              for c_ in ld(pl.multiple_of(r0 + rpd, 8), (k + 1) % nbuf):
                c_.start()

            return carry

          jax.lax.fori_loop(0, nch, ch_body, 0)

          def dr(k, carry):  # drain the scatters still in flight: those of the last min(nch, nbuf) chunks
            sc_d(k % nbuf).wait()
            return carry

          jax.lax.fori_loop(jnp.maximum(nch - nbuf, 0), nch, dr, 0)
          if FENCE_SCATTER:  # the block's adds landed before the next block's / the copy-back (see FENCE_SCATTER)

            @pl.when(nch > 0)
            def _():
              pltpu.sync_copy(zb.at[pl.ds(0, FENCE_ROWS), pl.ds(0, 128)], shared.at[pl.ds(key_tile, FENCE_ROWS), pl.ds(0, 128)])

        @pl.loop(0, r_pad // lanes)
        def _(jb):
          lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
          hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
          for l in range(lanes):
            seg_body(lov[l], hiv[l])  # pylint: disable=cell-var-from-loop

      pltpu.sync_copy(shared.at[pl.ds(my0, sub_keys)], o_hbm.at[pl.ds(k0 + my0, sub_keys)])

  return pl.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct((s_pad, d), jnp.float32),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=not DEBUG_CHECKS),
      scratch_types=[
          pltpu.VMEM((2, 1, r_pad), jnp.int32),
          pltpu.VMEM((nbuf, rpd, d), jnp.float32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((lanes, d), jnp.float32),
          pltpu.VMEM_SHARED((key_tile + lanes, d), jnp.float32),
          pltpu.SemaphoreType.DMA((nbuf,)),
          pltpu.SemaphoreType.DMA((nbuf,)),
      ],
      name="dsa_sc_scatter_add_det",
  )(bnd, *keyss, *dls, *(() if init is None else (init,)))


# In-place deterministic scatter-add (INPLACE_SCATTER). The chained per-chunk calls of sc_scatter_add_det each read
# the whole f32 dKV accumulator [S_pad, 640] into shared memory and write it back (256K: 2 x 671 MB per call, eight
# calls per layer), although a chunk's queries only reach the keys before them: under the load-balanced CP layout the
# early-half chunks of rank r touch only the first (r + 1) / 32 of the keys. Here the accumulator is updated in place
# (a mutable array the kernel writes, the pattern of tokamax ops/masked_dense_mla/scatter_utils.py, Apache-2.0) and a
# subcore skips the read / write-back of its key sub-tile when no partial row of this call falls into it. Every key's
# additions happen in the same order as in sc_scatter_add_det (same walk over inputs and blocks), and an untouched
# sub-tile keeps its value exactly, so the result is bitwise the same.
INPLACE_SCATTER = False
PREFETCH_SCATTER = False  # in-place scatter: next block's first load issued before the current block's drain
# VEC_SCATTER: in-place scatter-add whose additions are vector instructions in program order (sc_scatter_add_det_vec).
# The add-DMA kernels rely on a block's adds having landed in shared memory before the next block's adds start, but
# the wait of an indirect scatter only covers the read of its source ("Scatters lack a write fence; wait() only
# awaits the read", jax/_src/pallas/mosaic/sc_lowering.py): their per-key order holds by timing, not by guarantee.
VEC_SCATTER = False
# FENCE_SCATTER: in-place scatter-add (add-DMA kernel) with a write fence after each query block's adds: once the
# block's add-DMAs have read their sources (the drain), a one-tile local copy into the discard rows of the shared
# accumulator is issued and waited for its write. On SparseCore that copy is a push stream, and the write wait of a
# push stream fences every stream the subcore issued before it (jax pallas mosaic pipeline.py,
# output_wait_read_only), so the block's indirect adds have landed before the next block's adds start: each key's
# (input, block) order no longer rests on timing. One small DMA + its write latency per non-empty block range; the
# next block's first row load is already in flight (prefetch), so it overlaps. No arithmetic changes: same additions,
# same order as sc_scatter_add_det / _vec when the timing held. The same fence also closes the other add-DMA scatter
# kernels before they copy the shared accumulator back (the copy-back would otherwise read rows whose last adds
# have not landed): per block in sc_scatter_add_det, before the final barrier in sc_scatter_add_multi.
FENCE_SCATTER = False
FENCE_ROWS = 8  # the fence copy is one (8, 128) f32 tile into the first discard rows (4 KiB of TileSpmem)
# SCATTER_LOAD_SLOTS (dsa_scatter_load_slots): partial-row load slots of the in-place add-DMA scatter. 2 is the
# schedule above (one load ahead). > 2: the (block, descriptor) pairs of a key sub-tile form one stream whose loads
# run up to SCATTER_LOAD_SLOTS - 1 descriptors ahead of the adds, across block drains and fences (loads never touch
# the accumulator); the adds, their block order and the per-block drain / fence are unchanged, so every key's
# additions happen in the same order (bitwise the same). Each slot has its own load and add semaphore; reusing a
# slot waits for that slot's own previous add. At 256K most (block, sub-tile) ranges are one 16-row descriptor, so
# with two slots the load latency of every range is exposed. Shared memory: 640 wide with key_tile 2048 fits 4.
SCATTER_LOAD_SLOTS = 2


def touched_subtiles(rngs, lanes: int):
  """[E, lanes] int32: 1 where key sub-tile e receives a partial row from any input (some block's fine range
  [rng[e, b], rng[e + 1, b]) is non-empty), replicated over the lanes so a subcore reads it with one row copy."""
  t = None
  for r in rngs:
    hit = jnp.any(r[1:] > r[:-1], axis=1)
    t = hit if t is None else t | hit
  return jnp.broadcast_to(t.astype(jnp.int32)[:, None], (t.shape[0], lanes))


def sc_scatter_add_det_inplace(
    dls, keyss, rngs, acc, *, key_tile=2048, rows_per_desc=16, nbuf=2, deps=(), prefetch=None, vec=None, fence=None
):
  """acc [S_pad, D] f32 += the partial rows (same walk and addition order as sc_scatter_add_det with init=acc); the
  accumulator is updated in place and untouched key sub-tiles are neither read nor written. Returns the new acc.
  deps: arrays the call must run after (read by nothing; e.g. a one-element slice of an earlier version of acc, so
  that slice is taken before this call overwrites the buffer instead of forcing a copy of it).
  prefetch (PREFETCH_SCATTER): issue the first partial-row load of the next query block's range before draining
  the current block's add-DMAs, so the HBM load latency overlaps the drain (a block's range in a sub-tile is mostly
  one 16-row descriptor at 256K). Only loads move earlier; a block's adds still start after the previous block's
  adds completed, so every key's addition order is unchanged (bitwise the same) -- as far as the add-DMAs complete
  in issue order, which the hardware does not promise (see VEC_SCATTER).
  vec (VEC_SCATTER): sc_scatter_add_det_vec, the additions done by vector instructions in program order.
  fence (FENCE_SCATTER): a push-stream write fence after each block's adds (see FENCE_SCATTER)."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  if VEC_SCATTER if vec is None else vec:
    return sc_scatter_add_det_vec(dls, keyss, rngs, acc, key_tile=key_tile, rows_per_desc=rows_per_desc, deps=deps)
  if SCATTER_LOAD_SLOTS > 2:
    return sc_scatter_add_det_inplace_deep(
        dls, keyss, rngs, acc, key_tile=key_tile, rows_per_desc=rows_per_desc, load_slots=SCATTER_LOAD_SLOTS,
        deps=deps, fence=FENCE_SCATTER if fence is None else fence,
    )
  prefetch = PREFETCH_SCATTER if prefetch is None else prefetch
  fence = FENCE_SCATTER if fence is None else fence
  meta_lib.require(nbuf == 2 or not prefetch, "sc_scatter_add_det_inplace: prefetch assumes two load slots")
  n_in = len(dls)
  d = dls[0].shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes, ncores, nsub = sc.num_lanes, _cores(sc.num_cores), sc.num_subcores
  sub_keys = key_tile // nsub
  s_pad = acc.shape[0]
  meta_lib.require(
      s_pad % (key_tile * ncores) == 0 and acc.shape[1] == d and acc.dtype == jnp.float32,
      f"sc_scatter_add_det_inplace: accumulator {acc.shape} {acc.dtype} must be f32 [k * {key_tile * ncores}, {d}]",
  )
  meta_lib.require(
      all(r.shape[0] == s_pad // sub_keys + 1 for r in rngs),
      f"sc_scatter_add_det_inplace: fine ranges need {s_pad // sub_keys + 1} edges, got {[r.shape for r in rngs]}",
  )
  t = s_pad // key_tile
  rpd = rows_per_desc
  r_pad = -(-max(r.shape[1] for r in rngs) // lanes) * lanes
  r_buf = r_pad + lanes  # one extra lane group of empty ranges: the prefetch looks one block ahead
  bnd = jnp.stack([jnp.pad(r, ((0, 0), (0, r_buf - r.shape[1]))) for r in rngs])  # [n_in, E+1, R_pad + lanes]
  bnd = bnd.reshape(n_in, bnd.shape[1], 1, r_buf)
  flags = touched_subtiles(rngs, lanes)  # [E, lanes]
  mesh = plsc.VectorSubcoreMesh(num_cores=ncores, num_subcores=nsub, core_axis_name="core", subcore_axis_name="subcore")

  n_dep = len(deps)

  def kernel(bnd_hbm, flag_hbm, *rest):
    idx_refs, x_refs, rest = rest[:n_in], rest[n_in : 2 * n_in], rest[2 * n_in + n_dep :]
    acc_hbm, bnd_s, fl_v, buf, iv, lv, shared, lsem, ssem, *fz = rest  # fz: the fence copy's source (fence only)
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    def wfence(nch):
      """FENCE_SCATTER: after a non-empty block's drain, a push-stream copy into the discard rows (never read back),
      waited for its write: fences the block's indirect adds."""
      if fence:

        @pl.when(nch > 0)
        def _():
          pltpu.sync_copy(fz[0], shared.at[pl.ds(key_tile, FENCE_ROWS), pl.ds(0, 128)])

    def sc_d(b):  # add-DMA of buffer b; one semaphore per buffer: reusing b waits for b's own add (no in-order
      # completion assumed; same fix as the hardening branch 96283e642 / tokamax 2ca7f02 for the chained kernels)
      return pltpu.make_async_copy(buf.at[b], shared.at[lv.at[b]], ssem.at[b])

    @pl.loop(0, t // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm.at[e], fl_v)

      @pl.when(fl_v[pl.ds(0, lanes)][0] != 0)
      def _():
        pltpu.sync_copy(acc_hbm.at[pl.ds(k0 + my0, sub_keys)], shared.at[pl.ds(my0, sub_keys)])
        for inp in range(n_in):
          x_cur, i_cur = x_refs[inp], idx_refs[inp]

          def ld(r0, b, x_cur=x_cur, i_cur=i_cur):
            return (
                pltpu.make_async_copy(x_cur.at[pl.ds(r0, rpd)], buf.at[b], lsem.at[b]),
                pltpu.make_async_copy(i_cur.at[pl.ds(r0, rpd)], iv.at[b], lsem.at[b]),
            )

          pltpu.sync_copy(bnd_hbm.at[inp, e], bnd_s.at[0])
          pltpu.sync_copy(bnd_hbm.at[inp, e + 1], bnd_s.at[1])

          def seg_body(lo, hi, ld=ld):
            loa = (lo // 8) * 8
            nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)

            @pl.when(nch > 0)
            def _():
              for c_ in ld(pl.multiple_of(loa, 8), 0):
                c_.start()

            def ch_body(k, carry):
              b = k % nbuf
              r0 = pl.multiple_of(loa + k * rpd, 8)
              for c_ in ld(r0, b):
                c_.wait()
              for q in range(rpd // lanes):
                rid = r0 + q * lanes + jax.lax.iota(jnp.int32, lanes)
                lv[b, pl.ds(q * lanes, lanes)] = jnp.where(
                    (rid >= lo) & (rid < hi),
                    iv[b, pl.ds(q * lanes, lanes)] - k0,
                    key_tile + jax.lax.iota(jnp.int32, lanes),
                )
              sc_d(b).start(add=True)

              @pl.when(k + 1 < nch)
              def _():
                @pl.when(k + 1 >= nbuf)
                def _():  # buffer (k + 1) % nbuf (and its lv) is reused: its previous add must be done
                  sc_d((k + 1) % nbuf).wait()

                for c_ in ld(pl.multiple_of(r0 + rpd, 8), (k + 1) % nbuf):
                  c_.start()

              return carry

            jax.lax.fori_loop(0, nch, ch_body, 0)

            def dr(k, carry):  # drain the adds still in flight: those of the last min(nch, nbuf) descriptors
              sc_d(k % nbuf).wait()
              return carry

            jax.lax.fori_loop(jnp.maximum(nch - nbuf, 0), nch, dr, 0)
            wfence(nch)

          def range_pf(lo, hi, lo_n, hi_n, g, pend, ld=ld):
            """One block's range [lo, hi) with descriptors in slots g, g + 1, ... (mod 2); pend: its first load
            is already in flight. Ends with the next range's first load in flight (if it has rows) and all of
            this range's adds complete. Returns (g + descriptors, next range pending)."""
            loa = (lo // 8) * 8
            nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)
            loa_n = (lo_n // 8) * 8
            nxt = hi_n > lo_n

            @pl.when((nch > 0) & (pend == 0))
            def _():
              for c_ in ld(pl.multiple_of(loa, 8), g % 2):
                c_.start()

            def ch_body(k, carry):
              b = (g + k) % 2
              r0 = pl.multiple_of(loa + k * rpd, 8)
              for c_ in ld(r0, b):
                c_.wait()
              for q in range(rpd // lanes):
                rid = r0 + q * lanes + jax.lax.iota(jnp.int32, lanes)
                lv[b, pl.ds(q * lanes, lanes)] = jnp.where(
                    (rid >= lo) & (rid < hi),
                    iv[b, pl.ds(q * lanes, lanes)] - k0,
                    key_tile + jax.lax.iota(jnp.int32, lanes),
                )
              sc_d(b).start(add=True)

              @pl.when(k + 1 < nch)
              def _():
                @pl.when(k + 1 >= 2)
                def _():
                  sc_d((g + k + 1) % 2).wait()  # the slot about to be reloaded: its add (descriptor k - 1) is done

                for c_ in ld(pl.multiple_of(r0 + rpd, 8), (g + k + 1) % 2):
                  c_.start()

              return carry

            jax.lax.fori_loop(0, nch, ch_body, 0)
            # adds in flight now: descriptors max(nch - 2, 0) .. nch - 1
            early = nxt & (nch >= 2)

            @pl.when(early)
            def _():
              sc_d((g + nch) % 2).wait()  # slot (g + nch) % 2 = descriptor nch - 2's: wait for its own add

            @pl.when(nxt)
            def _():  # the next block's first load (its slot is free: see above, or nch < 2)
              for c_ in ld(pl.multiple_of(loa_n, 8), (g + nch) % 2):
                c_.start()

            def dr(k, carry):  # the remaining adds of this block, each on its own slot's semaphore
              sc_d((g + k) % 2).wait()
              return carry

            jax.lax.fori_loop(jnp.maximum(nch - 2, 0) + jnp.where(early, 1, 0), nch, dr, 0)
            wfence(nch)
            return g + nch, nxt.astype(jnp.int32)

          if prefetch:

            def jb_body(jb, carry):
              g, pend = carry
              lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
              hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
              lon = bnd_s[0, 0, pl.ds((jb + 1) * lanes, lanes)]  # next lane group (empty past r_pad)
              hin = bnd_s[1, 0, pl.ds((jb + 1) * lanes, lanes)]
              for l in range(lanes):
                lo_n, hi_n = (lov[l + 1], hiv[l + 1]) if l + 1 < lanes else (lon[0], hin[0])
                g, pend = range_pf(lov[l], hiv[l], lo_n, hi_n, g, pend)  # pylint: disable=cell-var-from-loop
              return g, pend

            jax.lax.fori_loop(0, r_pad // lanes, jb_body, (jnp.int32(0), jnp.int32(0)))
          else:

            @pl.loop(0, r_pad // lanes)
            def _(jb):
              lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
              hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
              for l in range(lanes):
                seg_body(lov[l], hiv[l])  # pylint: disable=cell-var-from-loop

        pltpu.sync_copy(shared.at[pl.ds(my0, sub_keys)], acc_hbm.at[pl.ds(k0 + my0, sub_keys)])

  acc_ref = jax.new_ref(acc)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=True),
      scratch_types=[
          pltpu.VMEM((2, 1, r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((nbuf, rpd, d), jnp.float32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM_SHARED((key_tile + lanes, d), jnp.float32),
          pltpu.SemaphoreType.DMA((nbuf,)),
          pltpu.SemaphoreType.DMA((nbuf,)),
          *([pltpu.VMEM((FENCE_ROWS, 128), jnp.float32)] if fence else []),
      ],
      name="dsa_sc_scatter_add_det_inplace",
  )(bnd, flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


def sc_scatter_add_det_inplace_deep(
    dls, keyss, rngs, acc, *, key_tile=2048, rows_per_desc=16, load_slots=4, deps=(), fence=False
):
  """sc_scatter_add_det_inplace with load_slots partial-row load slots (SCATTER_LOAD_SLOTS): per input and key
  sub-tile, the (block, descriptor) pairs are one stream; loads run up to load_slots - 1 descriptors ahead of the
  adds (across block drains / fences); adds in the same order with the same per-block drain (+ fence) as the
  production schedule. Inputs are walked in order, each its own stream, as in sc_scatter_add_det."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  nbuf = int(load_slots)
  meta_lib.require(nbuf >= 2, f"sc_scatter_add_det_inplace_deep: load_slots {nbuf} must be >= 2")
  n_in = len(dls)
  d = dls[0].shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes, ncores, nsub = sc.num_lanes, _cores(sc.num_cores), sc.num_subcores
  sub_keys = key_tile // nsub
  s_pad = acc.shape[0]
  meta_lib.require(
      s_pad % (key_tile * ncores) == 0 and acc.shape[1] == d and acc.dtype == jnp.float32,
      f"sc_scatter_add_det_inplace_deep: accumulator {acc.shape} {acc.dtype} must be f32 [k * {key_tile * ncores}, {d}]",
  )
  meta_lib.require(
      all(r.shape[0] == s_pad // sub_keys + 1 for r in rngs),
      f"sc_scatter_add_det_inplace_deep: fine ranges need {s_pad // sub_keys + 1} edges, got {[r.shape for r in rngs]}",
  )
  t = s_pad // key_tile
  rpd = rows_per_desc
  ahead = nbuf - 1
  r_pad = -(-max(r.shape[1] for r in rngs) // lanes) * lanes
  r_buf = r_pad + lanes  # room for the unaligned lane-group read of the last block's bound
  bnd = jnp.stack([jnp.pad(r, ((0, 0), (0, r_buf - r.shape[1]))) for r in rngs])  # pad blocks: empty
  bnd = bnd.reshape(n_in, bnd.shape[1], 1, r_buf)
  flags = touched_subtiles(rngs, lanes)
  mesh = plsc.VectorSubcoreMesh(num_cores=ncores, num_subcores=nsub, core_axis_name="core", subcore_axis_name="subcore")
  n_dep = len(deps)

  def kernel(bnd_hbm, flag_hbm, *rest):
    idx_refs, x_refs, rest = rest[:n_in], rest[n_in : 2 * n_in], rest[2 * n_in + n_dep :]
    acc_hbm, bnd_s, fl_v, buf, iv, lv, shared, lsem, ssem, *fz = rest
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    def sc_d(s_):
      return pltpu.make_async_copy(buf.at[s_], shared.at[lv.at[s_]], ssem.at[s_])

    def bounds(b):  # block b's [lo, hi) in this sub-tile (dynamic b: unaligned lane-group read, lane 0)
      return bnd_s[0, 0, pl.ds(b, lanes)][0], bnd_s[1, 0, pl.ds(b, lanes)][0]

    def blk(b):
      lo, hi = bounds(b)
      loa = (lo // 8) * 8
      return loa, jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)

    def next_nonempty(b):  # smallest b' >= b with a descriptor, or r_pad
      return jax.lax.while_loop(lambda bb: (bb < r_pad) & (blk(jnp.minimum(bb, r_pad - 1))[1] == 0), lambda bb: bb + 1, b)

    @pl.loop(0, t // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm.at[e], fl_v)

      @pl.when(fl_v[pl.ds(0, lanes)][0] != 0)
      def _():
        pltpu.sync_copy(acc_hbm.at[pl.ds(k0 + my0, sub_keys)], shared.at[pl.ds(my0, sub_keys)])
        for inp in range(n_in):
          x_cur, i_cur = x_refs[inp], idx_refs[inp]

          def ld(r0, s_, x_cur=x_cur, i_cur=i_cur):
            return (
                pltpu.make_async_copy(x_cur.at[pl.ds(r0, rpd)], buf.at[s_], lsem.at[s_]),
                pltpu.make_async_copy(i_cur.at[pl.ds(r0, rpd)], iv.at[s_], lsem.at[s_]),
            )

          pltpu.sync_copy(bnd_hbm.at[inp, e], bnd_s.at[0])
          pltpu.sync_copy(bnd_hbm.at[inp, e + 1], bnd_s.at[1])

          # stream state: lb, lk = next descriptor to load (block, index); lloa, lnch = that block's walk;
          # nl / na / nw = loads issued / adds issued / adds waited (stream order)
          def wait_add(st):
            sc_d(st[6] % nbuf).wait()
            return st[:6] + (st[6] + 1,)

          def issue_load(st, ld=ld):
            # slot nl % nbuf last held descriptor nl - nbuf: its own add must be done before the rows are reused
            st = jax.lax.while_loop(lambda s_: s_[6] <= s_[4] - nbuf, wait_add, st)
            lb, lk, lloa, lnch, nl, na, nw = st
            for c_ in ld(pl.multiple_of(lloa + lk * rpd, 8), nl % nbuf):
              c_.start()
            lk = lk + 1
            done_blk = lk >= lnch
            lb2 = jnp.where(done_blk, next_nonempty(lb + 1), lb)
            loa2, nch2 = blk(jnp.minimum(lb2, r_pad - 1))
            return (lb2, jnp.where(done_blk, 0, lk), jnp.where(done_blk, loa2, lloa), jnp.where(done_blk, nch2, lnch),
                    nl + 1, na, nw)

          def topup(st, issue_load=issue_load):  # up to `ahead` loads in flight beyond the adds issued
            return jax.lax.while_loop(lambda s_: (s_[4] < s_[5] + ahead) & (s_[0] < r_pad), issue_load, st)

          lb0 = next_nonempty(jnp.int32(0))
          loa0, nch0 = blk(jnp.minimum(lb0, r_pad - 1))
          z = jnp.int32(0)

          def blk_body(b, st, ld=ld, topup=topup):
            lo, hi = bounds(b)
            loa = (lo // 8) * 8
            nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)

            def k_body(k, st):
              st = topup(st)  # descriptor na's load is in flight (ahead >= 1)
              s_ = st[5] % nbuf
              for c_ in ld(0, s_):
                c_.wait()
              r0 = loa + k * rpd
              for q in range(rpd // lanes):
                rid = r0 + q * lanes + jax.lax.iota(jnp.int32, lanes)
                lv[s_, pl.ds(q * lanes, lanes)] = jnp.where(
                    (rid >= lo) & (rid < hi),
                    iv[s_, pl.ds(q * lanes, lanes)] - k0,
                    key_tile + jax.lax.iota(jnp.int32, lanes),
                )
              sc_d(s_).start(add=True)
              return st[:5] + (st[5] + 1, st[6])

            st = jax.lax.fori_loop(0, nch, k_body, st)
            st = topup(st)  # the next blocks' loads go out before this block's drain / fence
            st = jax.lax.while_loop(lambda s_: s_[6] < s_[5], wait_add, st)  # drain: every add of this block
            if fence:

              @pl.when(nch > 0)
              def _():
                pltpu.sync_copy(fz[0], shared.at[pl.ds(key_tile, FENCE_ROWS), pl.ds(0, 128)])

            return st

          jax.lax.fori_loop(0, r_pad, blk_body, (lb0, z, loa0, nch0, z, z, z))
        pltpu.sync_copy(shared.at[pl.ds(my0, sub_keys)], acc_hbm.at[pl.ds(k0 + my0, sub_keys)])

  acc_ref = jax.new_ref(acc)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=True),
      scratch_types=[
          pltpu.VMEM((2, 1, r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((nbuf, rpd, d), jnp.float32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM((nbuf, rpd), jnp.int32),
          pltpu.VMEM_SHARED((key_tile + lanes, d), jnp.float32),
          pltpu.SemaphoreType.DMA((nbuf,)),
          pltpu.SemaphoreType.DMA((nbuf,)),
          *([pltpu.VMEM((FENCE_ROWS, 128), jnp.float32)] if fence else []),
      ],
      name="dsa_sc_scatter_add_det_inplace",
  )(bnd, flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


def sc_scatter_add_det_vec(dls, keyss, rngs, acc, *, key_tile=2048, rows_per_desc=16, deps=()):
  """acc [S_pad, D] f32 += the partial rows, in place: the result of sc_scatter_add_det(_inplace) -- each key's rows
  added in (input, query block) order -- with the order fixed by the program. Subcore s of a key tile owns keys
  [k0 + 128 s, k0 + 128 (s + 1)); their accumulator lives in its private vector memory, a column band of `band`
  columns at a time (D / band passes). Per pass it loads the accumulator band, walks the inputs and every block's row
  range of its keys (rows by contiguous DMA, 16 at a time, the next descriptor's load in flight while the current one
  is added) and adds each live row to its key's band with vector adds, then writes the band back. No DMA writes to a
  location another DMA also writes, so nothing depends on DMA completion order. Untouched key sub-tiles are skipped
  (neither read nor written)."""
  from jax.experimental.pallas import tpu_sc as plsc  # SparseCore Pallas  # pylint: disable=import-outside-toplevel

  n_in = len(dls)
  d = dls[0].shape[1]
  sc = pltpu.get_tpu_info().sparse_core
  lanes, ncores, nsub = sc.num_lanes, _cores(sc.num_cores), sc.num_subcores
  sub_keys = key_tile // nsub
  band = 128
  rpd = rows_per_desc
  s_pad = acc.shape[0]
  meta_lib.require(d % band == 0, f"sc_scatter_add_det_vec: partial-row width {d} is not a multiple of {band}")
  meta_lib.require(rpd % 8 == 0 and rpd % lanes == 0, f"sc_scatter_add_det_vec: {rpd} rows per descriptor")
  meta_lib.require(
      s_pad % (key_tile * ncores) == 0 and acc.shape[1] == d and acc.dtype == jnp.float32,
      f"sc_scatter_add_det_vec: accumulator {acc.shape} {acc.dtype} must be f32 [k * {key_tile * ncores}, {d}]",
  )
  meta_lib.require(
      all(r.shape[0] == s_pad // sub_keys + 1 for r in rngs),
      f"sc_scatter_add_det_vec: fine ranges need {s_pad // sub_keys + 1} edges, got {[r.shape for r in rngs]}",
  )
  t = s_pad // key_tile
  n_pass = d // band
  r_pad = -(-max(r.shape[1] for r in rngs) // lanes) * lanes
  r_buf = r_pad + 2 * lanes  # empty ranges past the last block (the walk looks one ahead) + dynamic lane loads
  bnd = jnp.stack([jnp.pad(r, ((0, 0), (0, r_buf - r.shape[1]))) for r in rngs])  # [n_in, E+1, r_buf]
  bnd = bnd.reshape(n_in, bnd.shape[1], 1, r_buf)
  flags = touched_subtiles(rngs, lanes)
  mesh = plsc.VectorSubcoreMesh(num_cores=ncores, num_subcores=nsub, core_axis_name="core", subcore_axis_name="subcore")
  n_dep = len(deps)

  def kernel(bnd_hbm, flag_hbm, *rest):
    idx_refs, x_refs, rest = rest[:n_in], rest[n_in:2 * n_in], rest[2 * n_in + n_dep:]
    acc_hbm, bnd_s, fl_v, accv, buf, iv, lsem = rest
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    @pl.loop(0, t // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm.at[e], fl_v)

      @pl.when(fl_v[pl.ds(0, lanes)][0] != 0)
      def _():
        @pl.loop(0, n_pass)
        def _(ps):
          c0 = pl.multiple_of(ps * band, band)
          pltpu.sync_copy(acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)], accv)
          for inp in range(n_in):
            x_cur, i_cur = x_refs[inp], idx_refs[inp]

            def ld(r0, b, x_cur=x_cur, i_cur=i_cur, c0=c0):
              return (pltpu.make_async_copy(x_cur.at[pl.ds(r0, rpd), pl.ds(c0, band)], buf.at[b], lsem.at[b, 0]),
                      pltpu.make_async_copy(i_cur.at[pl.ds(r0, rpd)], iv.at[b, pl.ds(0, rpd)], lsem.at[b, 1]))

            pltpu.sync_copy(bnd_hbm.at[inp, e], bnd_s.at[0])
            pltpu.sync_copy(bnd_hbm.at[inp, e + 1], bnd_s.at[1])

            def add_desc(b, r0, lo, hi):
              """Add the live rows [lo, hi) of descriptor rows r0 .. r0 + rpd (slot b) to their keys' band, in row
              order (a loop, not unrolled: one row's adds are band / lanes vector ops)."""
              q0 = jnp.maximum(lo - r0, 0)
              q1 = jnp.minimum(hi - r0, rpd)

              def row_body(row, carry):
                kk = iv[b, pl.ds(row, lanes)][0] - (k0 + my0)
                for c in range(0, band, lanes):
                  accv[kk, pl.ds(c, lanes)] = accv[kk, pl.ds(c, lanes)] + buf[b, row, pl.ds(c, lanes)]
                return carry

              jax.lax.fori_loop(q0, q1, row_body, 0)

            def range_body(lo, hi, lo_n, hi_n, g, pend, ld=ld):
              """One block's range, descriptors in slots g, g + 1, ... (mod 2); pend: its first load is in flight.
              Before adding its last descriptor, starts the next range's first load (if any). Returns (g', pend')."""
              loa = (lo // 8) * 8
              nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)
              loa_n = (lo_n // 8) * 8
              nxt = hi_n > lo_n

              @pl.when((nch > 0) & (pend == 0))
              def _():
                for c_ in ld(pl.multiple_of(loa, 8), g % 2):
                  c_.start()

              def ch_body(k, carry):
                b = (g + k) % 2
                r0 = pl.multiple_of(loa + k * rpd, 8)
                for c_ in ld(r0, b):
                  c_.wait()

                # the other slot's previous descriptor was fully added in program order: reload it now
                @pl.when(k + 1 < nch)
                def _():
                  for c_ in ld(pl.multiple_of(r0 + rpd, 8), (g + k + 1) % 2):
                    c_.start()

                @pl.when((k + 1 == nch) & nxt)
                def _():
                  for c_ in ld(pl.multiple_of(loa_n, 8), (g + k + 1) % 2):
                    c_.start()

                add_desc(b, r0, lo, hi)
                return carry

              jax.lax.fori_loop(0, nch, ch_body, 0)
              return g + nch, (nxt & (nch > 0)).astype(jnp.int32)  # the next range's first load is in flight

            def blk_body(bb, carry):  # one block's range per iteration (the bounds read at a dynamic offset)
              g, pend = carry
              lo = bnd_s[0, 0, pl.ds(bb, lanes)][0]
              hi = bnd_s[1, 0, pl.ds(bb, lanes)][0]
              lo_n = bnd_s[0, 0, pl.ds(bb + 1, lanes)][0]
              hi_n = bnd_s[1, 0, pl.ds(bb + 1, lanes)][0]
              return range_body(lo, hi, lo_n, hi_n, g, pend)

            jax.lax.fori_loop(0, r_pad, blk_body, (jnp.int32(0), jnp.int32(0)))
          pltpu.sync_copy(accv, acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)])

  acc_ref = jax.new_ref(acc)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=True),
      scratch_types=[
          pltpu.VMEM((2, 1, r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((sub_keys, band), jnp.float32),
          pltpu.VMEM((2, rpd, band), jnp.float32),
          pltpu.VMEM((2, rpd + lanes), jnp.int32),  # keys; a dynamic-offset lane load at row rpd - 1 stays inside
          pltpu.SemaphoreType.DMA((2, 2)),
      ],
      name="dsa_sc_scatter_add_det_vec",
  )(bnd, flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)
