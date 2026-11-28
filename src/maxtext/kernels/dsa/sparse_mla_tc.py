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

"""DSA sparse MLA (absorbed, token-level top-k) on TensorCore: Pallas forward / backward.

Borrowed from the MoE path:
- a query block (QB queries x H heads = M = 256 rows) plays the "expert"; its union KV rows play the routed "tokens";
- union and membership computed outside the custom_vjp (meta.py); a segment table scalar-prefetched into SMEM drives a
  dynamic grid, and the kernels read union rows straight out of the per-block union through index_maps (as gmm_v2
  reads its group's rows through group offsets);
- the dKV scatter-add is turned into an accumulation the kernel owns (the MoE unsort-backward trick: never scatter in
  bf16, accumulate in f32 in a fixed order).

Latent layout: [S, 288] uint32, bf16 pairs (meta.pack_latent), unpacked in VMEM with a shift / mask.

Gathering the union rows (measured on v7x, one TensorCore):
- per-row DMA from HBM tops out at ~13-16 ns/row (60-79 M rows/s) for any row size 1-12 KB: the scalar unit's
  descriptor issue, not bytes. `sparse_mla_fwd_hbm` (v1) does this; it is the long-sequence path.
- when the whole latent fits in VMEM (S * 1536 B; 32K -> 50 MB of 64 MiB), the v2 kernels load it once and gather
  with dynamic-offset vector loads, 8 rows assembled into one aligned store: ~2.4 ns/row.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from maxtext.kernels.dsa import meta as meta_lib

NEG_INF = float("-inf")
W = 288  # packed words per latent row
DV_HALF = 256
NDUMMY = 8  # zero rows appended to a VMEM latent / accumulator for pad slots
# Debug only (interpret mode): keep unpacked latents and p / dS in f32 so the kernel logic can be checked to ~1e-6.
EXACT_DEBUG = False
# Timing ablations only (results are wrong): subset of {"gather", "unpack", "mask", "online", "rmw"}.
ABLATE = frozenset()


# Online-softmax guards (NaN safety when the sink is -inf, i.e. no sink, and a row selects no key). The running max
# starts at max(sink, M_FLOOR): finite, so alpha = exp(m_prev - m_new) is never exp(-inf + inf); with a finite sink
# m0 = sink and l0 = exp(0) = 1 exactly, so the result is bitwise unchanged. At the exit a row with l = 0 writes
# o = 0 and lse = m (finite), so the backward's exp(z - lse) stays 0 on masked slots. Shared by every forward kernel
# here and in sparse_mla_sc.
M_FLOOR = -0.7 * float(np.finfo(np.float32).max)


def init_ml(sink):
  """(m0, l0) of the online softmax from the sink (row statistic): m0 = max(sink, M_FLOOR), l0 = exp(sink - m0)."""
  m0 = jnp.maximum(sink, M_FLOOR)
  return m0, jnp.exp(sink - m0)


def lanes(x, n):
  """Row statistic (M, L) as an (M, n) operand: L = 1 broadcasts implicitly; L = 128 (lane-replicated, splash's
  layout) tiles whole vregs instead of a lane broadcast per use."""
  return x if x.shape[1] == 1 else jnp.tile(x, (1, n // x.shape[1]))


def finish(acc, l, m):
  """(o f32, lse) of a row block from the online-softmax state; l = 0 rows -> o = 0, lse = m."""
  pos = l > 0
  l1 = jnp.where(pos, l, 1.0)
  w = acc.shape[1]
  return jnp.where(lanes(pos, w), acc / lanes(l1, w), 0.0), jnp.where(pos, m + jnp.log(l1), m)


def safe_lse(lse):
  """lse for the backward's exp(z - lse): a non-finite lse (a row without keys and without a sink) -> M_FLOOR."""
  return jnp.where(jnp.isfinite(lse), lse, M_FLOOR)


def sink_grad(sink, lse, delta):
  """d sink [H] f32 = -sum_t exp(sink - lse[t]) * delta[t] (sink [H], lse / delta [T, H]), summed in f32. A -inf lse
  (a row without keys under a -inf sink, or a dropped row given lse = sink) goes through safe_lse: exp(-inf + inf)
  would be NaN; finite lse is untouched."""
  return -jnp.sum(jnp.exp(sink[None, :].astype(jnp.float32) - safe_lse(lse)) * delta, axis=0)


def _mm():
  return jnp.float32 if EXACT_DEBUG else jnp.bfloat16


def _unpack(w):
  lo = jax.lax.bitcast_convert_type(jnp.left_shift(w, jnp.uint32(16)), jnp.float32).astype(_mm())
  hi = jax.lax.bitcast_convert_type(jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32).astype(_mm())
  return lo, hi


def _split3(w):
  """(n, 288) u32 -> c_lo (n,256), c_hi (n,256), kpe (n,64) in natural order."""
  if "unpack" in ABLATE:
    v = pltpu.bitcast(w, jnp.bfloat16)[: w.shape[0]]
    return v[:, :DV_HALF], v[:, :DV_HALF], jnp.concatenate([v[:, DV_HALF:], v[:, DV_HALF:]], axis=1)
  lo, hi = _unpack(w)
  return lo[:, :DV_HALF], hi[:, :DV_HALF], jnp.concatenate([lo[:, DV_HALF:], hi[:, DV_HALF:]], axis=1)


def _nt(a, b):
  return jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)


def _nn(a, b):
  return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)


def _tn(a, b):
  return jax.lax.dot_general(a, b, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)


def _member_mask(bits_row, m_rows, seg, heads):
  if "mask" in ABLATE:
    return jnp.ones((m_rows, seg), bool)
  bits = jnp.broadcast_to(bits_row, (m_rows, seg))  # (M, SEG) int32; row m = query (m // H), head (m % H)
  r = jax.lax.div(jax.lax.broadcasted_iota(jnp.int32, (m_rows, seg), 0), jnp.int32(heads))  # non-negative: = //
  return jnp.bitwise_and(jnp.right_shift(bits, r), 1) == 1


def _vgather(lat_vmem, row_fn, stage, seg, unroll):
  """stage[j] = lat_vmem[row_fn(j, j % 8)] for j < seg; 8 dynamic single-row loads -> one aligned (8, W) store."""
  if "gather" in ABLATE:
    return

  @pl.loop(0, seg // unroll)
  def _(i):
    b = i * unroll
    for g in range(unroll // 8):
      rows = [lat_vmem[pl.ds(row_fn(b + g * 8 + u, u), 1), :] for u in range(8)]
      stage[pl.ds(pl.multiple_of(b + g * 8, 8), 8), :] = jnp.concatenate(rows, axis=0)


def _common(meta):
  return (meta.num_seg.reshape(1), meta.seg_group, meta.seg_part, meta.seg_start, meta.seg_count)


# ------------------------------------------------------------------------------------------------ forward v2 (VMEM)
def _fwd_kernel(
    ns_ref,
    grp_ref,
    part_ref,
    start_ref,
    cnt_ref,
    rows_ref,
    mem_ref,
    qc_ref,
    qpe_ref,
    sink_ref,
    lat_hbm,
    o_ref,
    lse_ref,
    lat_vmem,
    stage,
    m_sc,
    l_sc,
    acc,
    sem,
    *,
    seg,
    heads,
    cap,
    unroll,
    s_keys,
):
  """v2 forward, one grid step per segment: gather the segment's union rows from the VMEM latent, online softmax over
  them."""
  del part_ref, start_ref, cnt_ref
  s = pl.program_id(0)
  ns = ns_ref[0]
  b = grp_ref[s]
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != b)
  last = jnp.logical_or(s == ns - 1, grp_ref[jnp.minimum(s + 1, cap - 1)] != b)
  m_rows = qc_ref.shape[1]

  @pl.when(s == 0)
  def _():
    cp = pltpu.make_async_copy(lat_hbm, lat_vmem.at[pl.ds(0, s_keys), :], sem.at[0])
    cp.start()
    lat_vmem[pl.ds(s_keys, NDUMMY), :] = jnp.zeros((NDUMMY, W), jnp.uint32)
    cp.wait()

  @pl.when(first)
  def _():
    m_sc[...], l_sc[...] = init_ml(sink_ref[...])
    acc[...] = jnp.zeros_like(acc)

  def row_fn(j, u):
    r = rows_ref[0, j]
    return jnp.where(r < s_keys, r, s_keys + u)

  _vgather(lat_vmem, row_fn, stage, seg, unroll)
  c_lo, c_hi, kpe = _split3(stage[...])
  qc = qc_ref[0]
  z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe_ref[0], kpe)
  z = jnp.where(_member_mask(mem_ref[...], m_rows, seg, heads), z, NEG_INF)
  m_prev = m_sc[...]
  m_new = jnp.maximum(m_prev, jnp.max(z, axis=1, keepdims=True))
  alpha = jnp.exp(m_prev - m_new)
  p = jnp.exp(z - m_new)
  l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
  pb = p.astype(_mm())
  if "online" in ABLATE:
    acc[:, :DV_HALF] += _nn(pb, c_lo)
    acc[:, DV_HALF:] += _nn(pb, c_hi)
  else:
    acc[:, :DV_HALF] = alpha * acc[:, :DV_HALF] + _nn(pb, c_lo)
    acc[:, DV_HALF:] = alpha * acc[:, DV_HALF:] + _nn(pb, c_hi)
  m_sc[...] = m_new

  @pl.when(last)
  def _():
    o, lse = finish(acc[...], l_sc[...], m_sc[...])
    o_ref[0] = o.astype(o_ref.dtype)
    lse_ref[0] = lse


def sparse_mla_fwd_v2(
    q_abs, lat, sink, meta: meta_lib.UnionMeta, *, heads, unroll=32, out_f32=False, interpret=False, vmem_limit_mb=63
):
  """q_abs [T, H, 576] (scaled), lat [S, 288] u32 (meta.pack_latent), sink [H] f32, meta with num_parts == 1.
  Returns o [T, H, 512] (q dtype, or f32), lse [T, H] f32 (includes sink). Needs (S + 8) * 1536 B of VMEM."""
  meta_lib.require(meta.num_parts == 1, f"forward takes a single-part segment table, got num_parts={meta.num_parts}")
  t, h, c = q_abs.shape
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb, m_rows = t // qb, qb * h
  s_keys = lat.shape[0]
  q = q_abs.reshape(nb, m_rows, c)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q_abs.dtype
  blk = lambda s, ns, g, p, st, ct: (g[s], 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=5,
      grid=(meta.num_seg,),
      in_specs=[
          pl.BlockSpec(
              (None, None, 1, seg), lambda s, ns, g, p, st, ct: (g[s], st[s] // seg, 0, 0), memory_space=pltpu.SMEM
          ),
          pl.BlockSpec((None, None, 1, seg), lambda s, ns, g, p, st, ct: (g[s], st[s] // seg, 0, 0)),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * DV_HALF), blk), pl.BlockSpec((1, m_rows, 1), blk)],
      scratch_shapes=[
          pltpu.VMEM((s_keys + NDUMMY, W), jnp.uint32),
          pltpu.VMEM((seg, W), jnp.uint32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 2 * DV_HALF), jnp.float32),
          pltpu.SemaphoreType.DMA((1,)),
      ],
  )
  kern = functools.partial(_fwd_kernel, seg=seg, heads=h, cap=cap, unroll=unroll, s_keys=s_keys)
  o, lse = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 2 * DV_HALF), out_dtype),
          jax.ShapeDtypeStruct((nb, m_rows, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=vmem_limit_mb * 1024 * 1024
      ),
      interpret=interpret,
      name="dsa_sparse_mla_fwd",
  )(*_common(meta), meta.ukey[:, :, None, :], meta.umem, q[..., :512], q[..., 512:], sink_rows, lat)
  return o.reshape(t, h, 2 * DV_HALF), lse.reshape(t, h)


# ------------------------------------------------------------------------------------------------ forward v1 (HBM row DMA)
def _fwd_hbm_kernel(
    ns_ref,
    grp_ref,
    part_ref,
    start_ref,
    cnt_ref,
    rows_cur,
    rows_nxt,
    mem_ref,
    qc_ref,
    qpe_ref,
    sink_ref,
    lat_hbm,
    o_ref,
    lse_ref,
    buf,
    m_sc,
    l_sc,
    acc,
    sem,
    *,
    seg,
    heads,
    cap,
    unroll,
    s_keys,
):
  """v1 forward: the segment's union rows by per-row DMA from HBM (next segment's rows prefetched), online softmax."""
  del part_ref, start_ref, cnt_ref
  s = pl.program_id(0)
  ns = ns_ref[0]
  b = grp_ref[s]
  first = jnp.logical_or(s == 0, grp_ref[jnp.maximum(s - 1, 0)] != b)
  last = jnp.logical_or(s == ns - 1, grp_ref[jnp.minimum(s + 1, cap - 1)] != b)
  slot = s % 2
  m_rows = qc_ref.shape[1]

  def issue(rows_ref, sl):
    @pl.loop(0, seg // unroll)
    def _(i):
      base = i * unroll
      src = []
      for u in range(unroll):
        r = rows_ref[0, base + u]
        src.append(jnp.where(r < s_keys, r, ((base + u) * 104729) % s_keys))  # pad slots: scattered rows
      for u in range(unroll):
        pltpu.make_async_copy(lat_hbm.at[pl.ds(src[u], 1), :], buf.at[sl, pl.ds(base + u, 1), :], sem.at[sl]).start()

  @pl.when(s == 0)
  def _():
    issue(rows_cur, 0)

  @pl.when(s + 1 < ns)
  def _():
    issue(rows_nxt, 1 - slot)

  @pl.when(first)
  def _():
    m_sc[...], l_sc[...] = init_ml(sink_ref[...])
    acc[...] = jnp.zeros_like(acc)

  pltpu.make_async_copy(buf.at[slot], buf.at[slot], sem.at[slot]).wait()
  c_lo, c_hi, kpe = _split3(buf[slot])
  qc = qc_ref[0]
  z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe_ref[0], kpe)
  z = jnp.where(_member_mask(mem_ref[...], m_rows, seg, heads), z, NEG_INF)
  m_prev = m_sc[...]
  m_new = jnp.maximum(m_prev, jnp.max(z, axis=1, keepdims=True))
  alpha = jnp.exp(m_prev - m_new)
  p = jnp.exp(z - m_new)
  l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
  pb = p.astype(_mm())
  acc[:, :DV_HALF] = alpha * acc[:, :DV_HALF] + _nn(pb, c_lo)
  acc[:, DV_HALF:] = alpha * acc[:, DV_HALF:] + _nn(pb, c_hi)
  m_sc[...] = m_new

  @pl.when(last)
  def _():
    o, lse = finish(acc[...], l_sc[...], m_sc[...])
    o_ref[0] = o.astype(o_ref.dtype)
    lse_ref[0] = lse


def sparse_mla_fwd_hbm(q_abs, lat, sink, meta: meta_lib.UnionMeta, *, heads, unroll=64, out_f32=False, interpret=False):
  """Long-sequence forward: union rows gathered from HBM by one DMA each, next segment issued before the current one
  is consumed (double buffer). Same contract as sparse_mla_fwd_v2; no VMEM limit on S."""
  meta_lib.require(meta.num_parts == 1, f"forward takes a single-part segment table, got num_parts={meta.num_parts}")
  t, h, c = q_abs.shape
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb, m_rows = t // qb, qb * h
  q = q_abs.reshape(nb, m_rows, c)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q_abs.dtype
  blk = lambda s, ns, g, p, st, ct: (g[s], 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment

  def nxt(s, ns, g, p, st, ct):
    s1 = jnp.minimum(s + 1, ns[0] - 1)
    return (g[s1], st[s1] // seg, 0, 0)

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=5,
      grid=(meta.num_seg,),
      in_specs=[
          pl.BlockSpec(
              (None, None, 1, seg), lambda s, ns, g, p, st, ct: (g[s], st[s] // seg, 0, 0), memory_space=pltpu.SMEM
          ),
          pl.BlockSpec((None, None, 1, seg), nxt, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, None, 1, seg), lambda s, ns, g, p, st, ct: (g[s], st[s] // seg, 0, 0)),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * DV_HALF), blk), pl.BlockSpec((1, m_rows, 1), blk)],
      scratch_shapes=[
          pltpu.VMEM((2, seg, W), jnp.uint32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 2 * DV_HALF), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
  )
  kern = functools.partial(_fwd_hbm_kernel, seg=seg, heads=h, cap=cap, unroll=unroll, s_keys=lat.shape[0])
  o, lse = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 2 * DV_HALF), out_dtype),
          jax.ShapeDtypeStruct((nb, m_rows, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=64 * 1024 * 1024),
      interpret=interpret,
      name="dsa_sparse_mla_fwd_hbm",
  )(
      *_common(meta),
      meta.ukey[:, :, None, :],
      meta.ukey[:, :, None, :],
      meta.umem,
      q[..., :512],
      q[..., 512:],
      sink_rows,
      lat,
  )
  return o.reshape(t, h, 2 * DV_HALF), lse.reshape(t, h)


# ------------------------------------------------------------------------------------------------ backward v2 (VMEM)
# No softmax state crosses segments in the backward (p = exp(z - lse)), so the key range is cut into num_parts parts
# whose latent slice (part_size x 1536 B) and f32 dKV accumulator (part_size x 2560 B) both stay in VMEM; segments are
# ordered part-major. A part's segment starts anywhere in the block's union row, so the kernel reads a two-chunk
# window (rows from SMEM, membership rotated into place). dKV rows are added into the VMEM accumulator by dynamic-row
# read-add-write, 8 rows per aligned step; the union is unique per block and pad slots go to 8 dummy zero rows, so no
# two slots of a step hit the same row. dQ accumulates per (part, block) in VMEM; parts are summed outside.
def _bwd_kernel(
    ns_ref,
    grp_ref,
    part_ref,
    start_ref,
    cnt_ref,
    rows0,
    rows1,
    mem0,
    mem1,
    qc_ref,
    qpe_ref,
    do_ref,
    lse_ref,
    delta_ref,
    lat_hbm,
    dq_ref,
    dlat_hbm,
    lat_vmem,
    acc_dl,
    stage,
    dls,
    dqc,
    dqpe,
    sem,
    *,
    seg,
    heads,
    cap,
    part_size,
    unroll,
):
  """v2 backward over (part, block) segments: dQ accumulated per block, dlat accumulated per key-range part in VMEM (f32,
  fixed order)."""
  s = pl.program_id(0)
  ns = ns_ref[0]
  g = grp_ref[s]
  part = part_ref[s]
  off = start_ref[s] % seg
  cnt = cnt_ref[s]
  prv, nxt = jnp.maximum(s - 1, 0), jnp.minimum(s + 1, cap - 1)
  g_first = jnp.logical_or(s == 0, grp_ref[prv] != g)
  g_last = jnp.logical_or(s == ns - 1, grp_ref[nxt] != g)
  p_first = jnp.logical_or(s == 0, part_ref[prv] != part)
  p_last = jnp.logical_or(s == ns - 1, part_ref[nxt] != part)
  base = part * part_size
  m_rows = qc_ref.shape[1]

  @pl.when(p_first)
  def _():
    cp = pltpu.make_async_copy(
        lat_hbm.at[pl.ds(pl.multiple_of(base, 8), part_size), :], lat_vmem.at[pl.ds(0, part_size), :], sem.at[0]
    )
    cp.start()
    lat_vmem[pl.ds(part_size, NDUMMY), :] = jnp.zeros((NDUMMY, W), jnp.uint32)
    acc_dl[...] = jnp.zeros_like(acc_dl)
    cp.wait()

  @pl.when(g_first)
  def _():
    dqc[...] = jnp.zeros_like(dqc)
    dqpe[...] = jnp.zeros_like(dqpe)

  def row_fn(j, u):
    jj = j + off
    r = jnp.where(jj < seg, rows0[0, jnp.minimum(jj, seg - 1)], rows1[0, jnp.maximum(jj - seg, 0)])
    return jnp.where(j < cnt, r - base, part_size + u)

  _vgather(lat_vmem, row_fn, stage, seg, unroll)
  bits2 = jnp.concatenate([mem0[...], mem1[...]], axis=1)  # (1, 2 SEG)
  bits = pltpu.roll(bits2, (2 * seg - off) % (2 * seg), 1)[:, :seg]
  bits = jnp.where(jax.lax.broadcasted_iota(jnp.int32, (1, seg), 1) < cnt, bits, 0)
  c_lo, c_hi, kpe = _split3(stage[...])
  qc, qpe, do = qc_ref[0], qpe_ref[0], do_ref[0]
  z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe, kpe)
  p = jnp.where(_member_mask(bits, m_rows, seg, heads), jnp.exp(z - safe_lse(lse_ref[0])), 0.0)
  dp = _nt(do[:, :DV_HALF], c_lo) + _nt(do[:, DV_HALF:], c_hi)
  ds = p * (dp - delta_ref[0])
  dsb, pb = ds.astype(_mm()), p.astype(_mm())
  if EXACT_DEBUG:
    qc, qpe, do = qc.astype(jnp.float32), qpe.astype(jnp.float32), do.astype(jnp.float32)
  dqc[:, :DV_HALF] += _nn(dsb, c_lo)
  dqc[:, DV_HALF:] += _nn(dsb, c_hi)
  dqpe[...] += _nn(dsb, kpe)
  dls[:, :DV_HALF] = _tn(dsb, qc[:, :DV_HALF]) + _tn(pb, do[:, :DV_HALF])
  dls[:, DV_HALF : 2 * DV_HALF] = _tn(dsb, qc[:, DV_HALF:]) + _tn(pb, do[:, DV_HALF:])
  dls[:, 2 * DV_HALF :] = _tn(dsb, qpe)

  @pl.loop(0, 0 if "rmw" in ABLATE else seg // 8)
  def _(i):
    j0 = pl.multiple_of(i * 8, 8)
    rr = [row_fn(j0 + u, u) for u in range(8)]
    cur = jnp.concatenate([acc_dl[pl.ds(rr[u], 1), :] for u in range(8)], axis=0) + dls[pl.ds(j0, 8), :]
    for u in range(8):
      acc_dl[pl.ds(rr[u], 1), :] = cur[u : u + 1]

  @pl.when(g_last)
  def _():
    dq_ref[0] = jnp.concatenate([dqc[...], dqpe[...]], axis=1)

  @pl.when(p_last)
  def _():
    cp = pltpu.make_async_copy(
        acc_dl.at[pl.ds(0, part_size), :], dlat_hbm.at[pl.ds(pl.multiple_of(base, 8), part_size), :], sem.at[1]
    )
    cp.start()
    cp.wait()


def sparse_mla_bwd_v2(
    q_abs, lat, meta_b: meta_lib.UnionMeta, lse, delta, do, *, heads, unroll=32, interpret=False, vmem_limit_mb=63
):
  """Returns dq_abs [T, H, 576] f32 and dlat [S, 576] f32 (natural c / k_pe order). meta_b = union_meta(...,
  num_parts=P) (can share union_core with the forward meta). lse, delta [T, H] f32; do [T, H, 512]."""
  t, h, c = q_abs.shape
  qb, seg, cap, npart, ps = meta_b.qb, meta_b.seg, meta_b.num_seg_cap, meta_b.num_parts, meta_b.part_size
  nb, m_rows = t // qb, qb * h
  s_keys = lat.shape[0]
  lat_p = jnp.pad(lat, ((0, npart * ps - s_keys), (0, 0)))
  q = q_abs.reshape(nb, m_rows, c)
  blk = lambda s, ns, g, p, st, ct: (g[s] % nb, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  c0 = lambda s, ns, g, p, st, ct: (g[s] % nb, st[s] // seg, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  c1 = lambda s, ns, g, p, st, ct: (g[s] % nb, st[s] // seg + 1, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=5,
      grid=(meta_b.num_seg,),
      in_specs=[
          pl.BlockSpec((None, None, 1, seg), c0, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, None, 1, seg), c1, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, None, 1, seg), c0),
          pl.BlockSpec((None, None, 1, seg), c1),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[
          pl.BlockSpec((1, m_rows, 576), lambda s, ns, g, p, st, ct: (g[s], 0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      scratch_shapes=[
          pltpu.VMEM((ps + NDUMMY, W), jnp.uint32),
          pltpu.VMEM((ps + NDUMMY, 576), jnp.float32),
          pltpu.VMEM((seg, W), jnp.uint32),
          pltpu.VMEM((seg, 576), jnp.float32),
          pltpu.VMEM((m_rows, 512), jnp.float32),
          pltpu.VMEM((m_rows, 64), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
  )
  kern = functools.partial(_bwd_kernel, seg=seg, heads=h, cap=cap, part_size=ps, unroll=unroll)
  dq_p, dlat = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((npart * nb, m_rows, 576), jnp.float32),
          jax.ShapeDtypeStruct((npart * ps, 576), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=vmem_limit_mb * 1024 * 1024
      ),
      interpret=interpret,
      name="dsa_sparse_mla_bwd",
  )(
      *_common(meta_b),
      meta_b.ukey[:, :, None, :],
      meta_b.ukey[:, :, None, :],
      meta_b.umem,
      meta_b.umem,
      q[..., :512],
      q[..., 512:],
      do.reshape(nb, m_rows, 512).astype(jnp.bfloat16),
      lse.reshape(nb, m_rows, 1).astype(jnp.float32),
      delta.reshape(nb, m_rows, 1).astype(jnp.float32),
      lat_p,
  )
  # groups / parts never visited keep garbage in dq_p / dlat (padding segments repeat the last group: max-scatter)
  real = (jnp.arange(cap) < meta_b.num_seg).astype(jnp.int32)
  g_vis = jnp.zeros((npart * nb,), jnp.int32).at[meta_b.seg_group].max(real) > 0
  p_vis = jnp.zeros((npart,), jnp.int32).at[meta_b.seg_part].max(real) > 0
  dq = jnp.sum(jnp.where(g_vis.reshape(npart, nb, 1, 1), dq_p.reshape(npart, nb, m_rows, 576), 0.0), axis=0)
  dlat = jnp.where(jnp.repeat(p_vis, ps)[:, None], dlat, 0.0)
  return dq.reshape(t, h, 576), dlat[:s_keys]


# ------------------------------------------------------------------------------------------------ custom_vjp wrapper
def build_meta(idx, valid, num_keys, heads, *, seg=512, num_parts=3, num_seg_cap=None, qb=None):
  """Integer metadata for one layer group (computed once, shared by forward and backward; IndexCache layers too)."""
  qb = qb or 256 // heads
  core = meta_lib.union_core(idx, valid, num_keys, qb, seg)
  return (
      meta_lib.union_meta(idx, valid, num_keys, qb, seg, core=core, num_seg_cap=num_seg_cap),
      meta_lib.union_meta(idx, valid, num_keys, qb, seg, num_parts=num_parts, core=core),
  )


def make_sparse_mla(heads, *, unroll=32, interpret=False):
  """f(q_abs [T,H,576], c [S,512], k_pe [S,64], sink [H], meta_f, meta_b) -> o [T,H,512]; metadata from build_meta,
  its cotangent is None. Residuals: packed latent, f32 O and lse (Δ uses the f32 O: d sink is sensitive to it)."""

  @jax.custom_vjp
  def f(q_abs, c, k_pe, sink, meta_f, meta_b):
    return _fwd(q_abs, c, k_pe, sink, meta_f, meta_b)[0]

  def _fwd(q_abs, c, k_pe, sink, meta_f, meta_b):
    lat = meta_lib.pack_latent(c, k_pe)
    o32, lse = sparse_mla_fwd_v2(q_abs, lat, sink, meta_f, heads=heads, unroll=unroll, out_f32=True, interpret=interpret)
    return o32.astype(q_abs.dtype), (q_abs, lat, sink, o32, lse, meta_b)

  def _bwd(res, do):
    q_abs, lat, sink, o32, lse, meta_b = res
    delta = jnp.sum(do.astype(jnp.float32) * o32, axis=-1)
    dq, dlat = sparse_mla_bwd_v2(q_abs, lat, meta_b, lse, delta, do, heads=heads, unroll=unroll, interpret=interpret)
    dsink = sink_grad(sink, lse, delta)
    return (
        dq.astype(q_abs.dtype),
        dlat[:, :512].astype(jnp.bfloat16),
        dlat[:, 512:].astype(jnp.bfloat16),
        dsink.astype(sink.dtype),
        None,
        None,
    )

  f.defvjp(_fwd, _bwd)
  return f


# ================================================================================================ v3
# Grid over query blocks (backward: over (part, block)), dynamic inner loop over the block's union segments: the
# per-grid-step fixed cost (~0.56 us measured, 2.8 ms of a 13.5 ms forward at 5000 segments) is paid per block, not
# per segment; union rows come from a flat per-block SMEM row (any offset is one scalar load); the gather of segment
# j + 1 is issued unconditionally next to the compute of segment j (the union row has two spare chunks of BIG) so the
# scheduler can interleave vector loads / stores with MXU work.
def _gather_unrolled(lat_vmem, row_fn, dst, seg):
  for g in range(seg // 8):
    rows = [lat_vmem[pl.ds(row_fn(g * 8 + u, u), 1), :] for u in range(8)]
    dst[pl.ds(g * 8, 8), :] = jnp.concatenate(rows, axis=0)


def _gather_loop(lat_vmem, row_fn, dst, seg, unroll):
  @pl.loop(0, seg // unroll)
  def _(i):
    b = i * unroll
    for g in range(unroll // 8):
      rows = [lat_vmem[pl.ds(row_fn(b + g * 8 + u, u), 1), :] for u in range(8)]
      dst[pl.ds(pl.multiple_of(b + g * 8, 8), 8), :] = jnp.concatenate(rows, axis=0)


def _fwd3_kernel(
    usize_ref,
    urow_ref,
    umem_ref,
    qc_ref,
    qpe_ref,
    sink_ref,
    lat_hbm,
    o_ref,
    lse_ref,
    lat_vmem,
    stage,
    m_sc,
    l_sc,
    acc,
    sem,
    *,
    seg,
    heads,
    s_keys,
    unroll,
    gather_mode,
):
  """v3 forward: one grid step per query block, dynamic loop over its union segments (gather of segment j + 1 next to the
  compute of j)."""
  b = pl.program_id(0)
  m_rows = qc_ref.shape[1]

  @pl.when(b == 0)
  def _():
    cp = pltpu.make_async_copy(lat_hbm, lat_vmem.at[pl.ds(0, s_keys), :], sem.at[0])
    cp.start()
    lat_vmem[pl.ds(s_keys, NDUMMY), :] = jnp.zeros((NDUMMY, W), jnp.uint32)
    cp.wait()

  n = jnp.maximum(pl.cdiv(usize_ref[b], seg), 1)
  m_sc[...], l_sc[...] = init_ml(sink_ref[...])
  acc[...] = jnp.zeros_like(acc)

  def gather(j, slot):
    def row_fn(i, u):
      r = urow_ref[0, j * seg + i]
      return jnp.where(r < s_keys, r, s_keys + u)

    if gather_mode == "unrolled":
      _gather_unrolled(lat_vmem, row_fn, stage.at[slot], seg)
    else:
      _gather_loop(lat_vmem, row_fn, stage.at[slot], seg, unroll)

  gather(0, 0)
  qc = qc_ref[0]
  qpe = qpe_ref[0]

  def body(j, carry):
    slot = j % 2
    gather(j + 1, 1 - slot)
    c_lo, c_hi, kpe = _split3(stage[slot])
    z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe, kpe)
    z = jnp.where(_member_mask(umem_ref[j], m_rows, seg, heads), z, NEG_INF)
    m_prev = m_sc[...]
    m_new = jnp.maximum(m_prev, jnp.max(z, axis=1, keepdims=True))
    alpha = jnp.exp(m_prev - m_new)
    p = jnp.exp(z - m_new)
    l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
    pb = p.astype(_mm())
    acc[:, :DV_HALF] = alpha * acc[:, :DV_HALF] + _nn(pb, c_lo)
    acc[:, DV_HALF:] = alpha * acc[:, DV_HALF:] + _nn(pb, c_hi)
    m_sc[...] = m_new
    return carry

  jax.lax.fori_loop(0, n, body, 0)
  o, lse = finish(acc[...], l_sc[...], m_sc[...])
  o_ref[0] = o.astype(o_ref.dtype)
  lse_ref[0] = lse


def sparse_mla_fwd_v3(
    q_abs,
    lat,
    sink,
    meta: meta_lib.UnionMeta,
    *,
    heads,
    unroll=32,
    out_f32=False,
    gather_mode="loop",
    interpret=False,
    vmem_limit_mb=63,
):
  """Same contract as sparse_mla_fwd_v2; uses only meta.ukey / umem / usize (no segment table)."""
  t, h, c = q_abs.shape
  qb, seg = meta.qb, meta.seg
  nb, m_rows = t // qb, qb * h
  s_keys = lat.shape[0]
  nc = meta.ukey.shape[1]
  q = q_abs.reshape(nb, m_rows, c)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q_abs.dtype
  blk = lambda b, us: (b, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=1,
      grid=(nb,),
      in_specs=[
          pl.BlockSpec((None, 1, nc * seg), blk, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, nc, 1, seg), lambda b, us: (b, 0, 0, 0)),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * DV_HALF), blk), pl.BlockSpec((1, m_rows, 1), blk)],
      scratch_shapes=[
          pltpu.VMEM((s_keys + NDUMMY, W), jnp.uint32),
          pltpu.VMEM((2, seg, W), jnp.uint32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 2 * DV_HALF), jnp.float32),
          pltpu.SemaphoreType.DMA((1,)),
      ],
  )
  kern = functools.partial(_fwd3_kernel, seg=seg, heads=h, s_keys=s_keys, unroll=unroll, gather_mode=gather_mode)
  o, lse = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 2 * DV_HALF), out_dtype),
          jax.ShapeDtypeStruct((nb, m_rows, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=vmem_limit_mb * 1024 * 1024
      ),
      interpret=interpret,
      name="dsa_sparse_mla_fwd3",
  )(meta.usize, meta.ukey.reshape(nb, 1, nc * seg), meta.umem, q[..., :512], q[..., 512:], sink_rows, lat)
  return o.reshape(t, h, 2 * DV_HALF), lse.reshape(t, h)


def _bwd3_kernel(
    pstart_ref,
    pcount_ref,
    urow_ref,
    umem_ref,
    qc_ref,
    qpe_ref,
    do_ref,
    lse_ref,
    delta_ref,
    lat_hbm,
    dq_ref,
    dlat_hbm,
    lat_vmem,
    acc_dl,
    stage,
    rloc,
    dls,
    dqc,
    dqpe,
    sem,
    *,
    seg,
    heads,
    part_size,
    unroll,
    gather_mode,
):
  """v3 backward: grid over (part, block), dynamic loop over the block's union rows inside the part."""
  part = pl.program_id(0)
  b = pl.program_id(1)
  nb = pl.num_programs(1)
  g = part * nb + b
  base = part * part_size
  m_rows = qc_ref.shape[1]

  @pl.when(b == 0)
  def _():
    cp = pltpu.make_async_copy(
        lat_hbm.at[pl.ds(pl.multiple_of(base, 8), part_size), :], lat_vmem.at[pl.ds(0, part_size), :], sem.at[0]
    )
    cp.start()
    lat_vmem[pl.ds(part_size, NDUMMY), :] = jnp.zeros((NDUMMY, W), jnp.uint32)
    acc_dl[...] = jnp.zeros_like(acc_dl)
    cp.wait()

  pstart = pstart_ref[g]
  pcount = pcount_ref[g]
  n = pl.cdiv(pcount, seg)
  dqc[...] = jnp.zeros_like(dqc)
  dqpe[...] = jnp.zeros_like(dqpe)

  def gather(j, slot):
    st = pstart + j * seg
    cnt = pcount - j * seg

    def row_fn(i, u):
      r = urow_ref[0, st + i]
      loc = jnp.where(i < cnt, r - base, part_size + u)
      rloc[slot, i] = loc
      return loc

    if gather_mode == "unrolled":
      _gather_unrolled(lat_vmem, row_fn, stage.at[slot], seg)
    else:
      _gather_loop(lat_vmem, row_fn, stage.at[slot], seg, unroll)

  @pl.when(n > 0)
  def _():
    gather(0, 0)

  qc, qpe, do = qc_ref[0], qpe_ref[0], do_ref[0]
  lse, delta = safe_lse(lse_ref[0]), delta_ref[0]
  if EXACT_DEBUG:
    qc32, qpe32, do32 = qc.astype(jnp.float32), qpe.astype(jnp.float32), do.astype(jnp.float32)
  else:
    qc32, qpe32, do32 = qc, qpe, do

  def body(j, carry):
    slot = j % 2
    gather(j + 1, 1 - slot)
    st = pstart + j * seg
    off = st % seg
    c0 = st // seg
    cnt = pcount - j * seg
    bits2 = jnp.concatenate([umem_ref[c0], umem_ref[c0 + 1]], axis=1)  # (1, 2 SEG)
    bits = pltpu.roll(bits2, (2 * seg - off) % (2 * seg), 1)[:, :seg]
    bits = jnp.where(jax.lax.broadcasted_iota(jnp.int32, (1, seg), 1) < cnt, bits, 0)
    c_lo, c_hi, kpe = _split3(stage[slot])
    z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe, kpe)
    p = jnp.where(_member_mask(bits, m_rows, seg, heads), jnp.exp(z - lse), 0.0)
    dp = _nt(do[:, :DV_HALF], c_lo) + _nt(do[:, DV_HALF:], c_hi)
    ds = p * (dp - delta)
    dsb, pb = ds.astype(_mm()), p.astype(_mm())
    dqc[:, :DV_HALF] += _nn(dsb, c_lo)
    dqc[:, DV_HALF:] += _nn(dsb, c_hi)
    dqpe[...] += _nn(dsb, kpe)
    dls[:, :DV_HALF] = _tn(dsb, qc32[:, :DV_HALF]) + _tn(pb, do32[:, :DV_HALF])
    dls[:, DV_HALF : 2 * DV_HALF] = _tn(dsb, qc32[:, DV_HALF:]) + _tn(pb, do32[:, DV_HALF:])
    dls[:, 2 * DV_HALF :] = _tn(dsb, qpe32)

    @pl.loop(0, 0 if "rmw" in ABLATE else seg // 8)
    def _(i):
      j0 = pl.multiple_of(i * 8, 8)
      rr = [rloc[slot, j0 + u] for u in range(8)]
      cur = jnp.concatenate([acc_dl[pl.ds(rr[u], 1), :] for u in range(8)], axis=0) + dls[pl.ds(j0, 8), :]
      for u in range(8):
        acc_dl[pl.ds(rr[u], 1), :] = cur[u : u + 1]

    return carry

  jax.lax.fori_loop(0, n, body, 0)
  dq_ref[0] = jnp.concatenate([dqc[...], dqpe[...]], axis=1)

  @pl.when(b == nb - 1)
  def _():
    cp = pltpu.make_async_copy(
        acc_dl.at[pl.ds(0, part_size), :], dlat_hbm.at[pl.ds(pl.multiple_of(base, 8), part_size), :], sem.at[1]
    )
    cp.start()
    cp.wait()


def sparse_mla_bwd_v3(
    q_abs,
    lat,
    meta: meta_lib.UnionMeta,
    lse,
    delta,
    do,
    *,
    heads,
    num_parts=3,
    unroll=32,
    gather_mode="loop",
    interpret=False,
    vmem_limit_mb=63,
):
  """Returns dq_abs [T, H, 576] f32 and dlat [S, 576] f32. Uses meta.ukey / umem / usize only."""
  t, h, c = q_abs.shape
  qb, seg = meta.qb, meta.seg
  nb, m_rows = t // qb, qb * h
  s_keys = lat.shape[0]
  nc = meta.ukey.shape[1]
  pstart, pcount, ps = meta_lib.part_bounds(meta.ukey, meta.usize, s_keys, num_parts)
  lat_p = jnp.pad(lat, ((0, num_parts * ps - s_keys), (0, 0)))
  q = q_abs.reshape(nb, m_rows, c)
  blk = lambda p, b, a0, a1: (b, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=2,
      grid=(num_parts, nb),
      in_specs=[
          pl.BlockSpec((None, 1, nc * seg), blk, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, nc, 1, seg), lambda p, b, a0, a1: (b, 0, 0, 0)),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
          pl.BlockSpec((1, m_rows, 1), blk),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[
          pl.BlockSpec((1, m_rows, 576), lambda p, b, a0, a1: (p * nb + b, 0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      scratch_shapes=[
          pltpu.VMEM((ps + NDUMMY, W), jnp.uint32),
          pltpu.VMEM((ps + NDUMMY, 576), jnp.float32),
          pltpu.VMEM((2, seg, W), jnp.uint32),
          pltpu.SMEM((2, seg), jnp.int32),
          pltpu.VMEM((seg, 576), jnp.float32),
          pltpu.VMEM((m_rows, 512), jnp.float32),
          pltpu.VMEM((m_rows, 64), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
  )
  kern = functools.partial(_bwd3_kernel, seg=seg, heads=h, part_size=ps, unroll=unroll, gather_mode=gather_mode)
  dq_p, dlat = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((num_parts * nb, m_rows, 576), jnp.float32),
          jax.ShapeDtypeStruct((num_parts * ps, 576), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY, pltpu.ARBITRARY), vmem_limit_bytes=vmem_limit_mb * 1024 * 1024
      ),
      interpret=interpret,
      name="dsa_sparse_mla_bwd3",
  )(
      pstart,
      pcount,
      meta.ukey.reshape(nb, 1, nc * seg),
      meta.umem,
      q[..., :512],
      q[..., 512:],
      do.reshape(nb, m_rows, 512).astype(jnp.bfloat16),
      lse.reshape(nb, m_rows, 1).astype(jnp.float32),
      delta.reshape(nb, m_rows, 1).astype(jnp.float32),
      lat_p,
  )
  dq = jnp.sum(dq_p.reshape(num_parts, nb, m_rows, 576), axis=0)
  return dq.reshape(t, h, 576), dlat[:s_keys]


# -------------------------------------------------------------------------------------- v3 forward, static double buffer
def _fwd3s_kernel(
    usize_ref,
    urow_ref,
    umem_ref,
    qc_ref,
    qpe_ref,
    sink_ref,
    lat_hbm,
    o_ref,
    lse_ref,
    lat_vmem,
    stage_a,
    stage_b,
    m_sc,
    l_sc,
    acc,
    sem,
    *,
    seg,
    heads,
    s_keys,
):
  """Two segments per trip with static buffers (A, B): gather(2i+1 -> B); compute(A); gather(2i+2 -> A); compute(B).
  A trailing segment past the union is all-masked (rows -> zero dummy rows, membership 0): exp(-inf) = 0 and
  alpha = 1, so it changes nothing."""
  b = pl.program_id(0)
  m_rows = qc_ref.shape[1]

  @pl.when(b == 0)
  def _():
    cp = pltpu.make_async_copy(lat_hbm, lat_vmem.at[pl.ds(0, s_keys), :], sem.at[0])
    cp.start()
    lat_vmem[pl.ds(s_keys, NDUMMY), :] = jnp.zeros((NDUMMY, W), jnp.uint32)
    cp.wait()

  n = jnp.maximum(pl.cdiv(usize_ref[b], seg), 1)
  m_sc[...], l_sc[...] = init_ml(sink_ref[...])
  acc[...] = jnp.zeros_like(acc)
  qc = qc_ref[0]
  qpe = qpe_ref[0]

  def gather(j, dst):
    def row_fn(i, u):
      r = urow_ref[0, j * seg + i]
      return jnp.where(r < s_keys, r, s_keys + u)

    _gather_unrolled(lat_vmem, row_fn, dst, seg)

  def compute(j, src):
    c_lo, c_hi, kpe = _split3(src[...])
    z = _nt(qc[:, :DV_HALF], c_lo) + _nt(qc[:, DV_HALF:], c_hi) + _nt(qpe, kpe)
    z = jnp.where(_member_mask(umem_ref[j], m_rows, seg, heads), z, NEG_INF)
    m_prev = m_sc[...]
    m_new = jnp.maximum(m_prev, jnp.max(z, axis=1, keepdims=True))
    alpha = jnp.exp(m_prev - m_new)
    p = jnp.exp(z - m_new)
    l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
    pb = p.astype(_mm())
    acc[:, :DV_HALF] = alpha * acc[:, :DV_HALF] + _nn(pb, c_lo)
    acc[:, DV_HALF:] = alpha * acc[:, DV_HALF:] + _nn(pb, c_hi)
    m_sc[...] = m_new

  gather(0, stage_a)

  def body(i, carry):
    j = 2 * i
    gather(j + 1, stage_b)
    compute(j, stage_a)
    gather(j + 2, stage_a)
    compute(j + 1, stage_b)
    return carry

  jax.lax.fori_loop(0, pl.cdiv(n, 2), body, 0)
  o, lse = finish(acc[...], l_sc[...], m_sc[...])
  o_ref[0] = o.astype(o_ref.dtype)
  lse_ref[0] = lse


def sparse_mla_fwd_v3s(
    q_abs, lat, sink, meta: meta_lib.UnionMeta, *, heads, out_f32=False, interpret=False, vmem_limit_mb=63
):
  """v3 forward with a static double buffer for the gathered rows (same inputs / outputs as sparse_mla_fwd_v3)."""
  t, h, c = q_abs.shape
  qb, seg = meta.qb, meta.seg
  nb, m_rows = t // qb, qb * h
  s_keys = lat.shape[0]
  nc = meta.ukey.shape[1]
  # the trip after an odd last segment reads chunk n + 1 <= nc - 1: union_core keeps two spare chunks
  q = q_abs.reshape(nb, m_rows, c)
  sink_rows = jnp.tile(sink.astype(jnp.float32), qb).reshape(m_rows, 1)
  out_dtype = jnp.float32 if out_f32 else q_abs.dtype
  blk = lambda b, us: (b, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=1,
      grid=(nb,),
      in_specs=[
          pl.BlockSpec((None, 1, nc * seg), blk, memory_space=pltpu.SMEM),
          pl.BlockSpec((None, nc, 1, seg), lambda b, us: (b, 0, 0, 0)),
          pl.BlockSpec((1, m_rows, 512), blk),
          pl.BlockSpec((1, m_rows, 64), blk),
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=[pl.BlockSpec((1, m_rows, 2 * DV_HALF), blk), pl.BlockSpec((1, m_rows, 1), blk)],
      scratch_shapes=[
          pltpu.VMEM((s_keys + NDUMMY, W), jnp.uint32),
          pltpu.VMEM((seg, W), jnp.uint32),
          pltpu.VMEM((seg, W), jnp.uint32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 2 * DV_HALF), jnp.float32),
          pltpu.SemaphoreType.DMA((1,)),
      ],
  )
  kern = functools.partial(_fwd3s_kernel, seg=seg, heads=h, s_keys=s_keys)
  o, lse = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((nb, m_rows, 2 * DV_HALF), out_dtype),
          jax.ShapeDtypeStruct((nb, m_rows, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,), vmem_limit_bytes=vmem_limit_mb * 1024 * 1024
      ),
      interpret=interpret,
      name="dsa_sparse_mla_fwd3s",
  )(meta.usize, meta.ukey.reshape(nb, 1, nc * seg), meta.umem, q[..., :512], q[..., 512:], sink_rows, lat)
  return o.reshape(t, h, 2 * DV_HALF), lse.reshape(t, h)
