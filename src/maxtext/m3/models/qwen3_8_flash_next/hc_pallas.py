# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pallas TPU kernels for the pre-block half of the 4-stream gated residual (hyper-connection).

Math per token (k streams of width e, low rank r; x is the [k * e] residual, g = 1 + norm scale):
  rstd_i  = rsqrt(mean(x_i^2) + eps)                    normed_i = x_i * rstd_i * g_i
  z       = normed @ [W_down | W_inject]                 (one matmul; W_inject sits in the padding lanes of W_down)
  down    = silu(z[:r] / k)                              up = sigmoid(down @ W_up)
  mixed   = mean_i(up_i * normed_i)                      inject = 2 * sigmoid(z[r:r + k] / k)

Forward: one kernel over token blocks reads the [tokens, k * e] residual once and writes `mixed`, the inject gate
and z ([tokens, R], R = r + k rounded up to 128 lanes), which is the only residual kept for the backward pass
besides the input itself.

Backward, two kernels:
  1. per token block (all streams): recompute normed / down / up, d(down) = sum_i dz_up_i @ W_up_i^T, and write
     dzc = d(z) ([tokens, R]); this is the only quantity that couples the streams.
  2. grid (stream, token block): everything else is stream-local given z and dzc -- d(normed), the RMSNorm
     backward (dx), and the parameter gradients. d(W_up), d([W_down | W_inject]) and d(scale) are accumulated in
     float32 in VMEM across the token blocks of the stream and written once, so each device produces one partial
     gradient per parameter (summed across devices outside the kernel by a single reduction each).
Full-size tensors are only read/written in the residual dtype; float32 lives in VMEM.
"""

import functools
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

LANES = 128
_F32 = jnp.float32


def _round_up(a: int, b: int) -> int:
  return (a + b - 1) // b * b


def layout(e: int, k: int, r: int) -> tuple[int, int, int]:
  """Returns (R, inj_off, ws): padded z width, first inject column, start of the 128-lane window holding them."""
  big = _round_up(r + k, LANES)
  ws = max(big - LANES, 0)
  inj_off = max(r, ws)
  assert inj_off + k <= big
  return big, inj_off, ws


def _dot(a, b, ca: int, cb: int, precision):
  return jax.lax.dot_general(a, b, (((ca,), (cb,)), ((), ())), precision=precision, preferred_element_type=_F32)


def _down(z: jax.Array, k: int, dt: Any) -> jax.Array:
  zk = z.astype(_F32) / k
  return (zk * jax.nn.sigmoid(zk)).astype(dt)


# The kernels below work on [rb rows, cw lanes] pieces in statically unrolled loops so each elementwise chain stays
# (mostly) in vector registers; whole-[rows, e] array expressions make Mosaic spill every intermediate to VMEM.


def _rstd(x_ref, rows, col0: int, e: int, eps: float):
  """Per-row rsqrt(mean(x^2) + eps) over x_ref[rows, col0:col0 + e], accumulated in 128-lane pieces."""
  ps, step = None, _lane_step(e)
  for c in range(0, e, step):
    xc = x_ref[rows, col0 + c : col0 + c + step].astype(_F32)
    ps = xc * xc if ps is None else ps + xc * xc
  return jax.lax.rsqrt(jnp.sum(ps, axis=-1, keepdims=True) / e + eps)


def _lane_step(w: int) -> int:
  """Width of the lane pieces partial sums are accumulated in (128, or all of w when it is not a multiple)."""
  return LANES if w % LANES == 0 else w


def _row_blocks(tb: int, rb: int):
  return [slice(r, r + rb) for r in range(0, tb, rb)]


def _norm_all(n_scr, x_ref, g_ref, *, k, e, eps, cw, rb, xdt, dt):
  for rows in _row_blocks(n_scr.shape[0], rb):
    for i in range(k):
      r = _rstd(x_ref, rows, i * e, e, eps)
      for c in range(0, e, cw):
        sl = slice(i * e + c, i * e + c + cw)
        n_scr[rows, sl] = (x_ref[rows, sl].astype(_F32) * r * g_ref[:, sl]).astype(xdt).astype(dt)


def _fwd_kernel(
    x_ref, g_ref, wc_ref, wu_ref, mixed_ref, z_ref, inj_ref, n_scr, *, k, e, eps, dt, xdt, ws, prec, cw, rb
):
  _norm_all(n_scr, x_ref, g_ref, k=k, e=e, eps=eps, cw=cw, rb=rb, xdt=xdt, dt=dt)
  z = _dot(n_scr[...], wc_ref[...], 1, 0, prec).astype(dt)
  z_ref[...] = z
  down = _down(z, k, dt)
  for rows in _row_blocks(n_scr.shape[0], rb):
    d_r = down[rows]
    for c in range(0, e, cw):
      acc = None
      for i in range(k):
        sl = slice(i * e + c, i * e + c + cw)
        up = jax.nn.sigmoid(_dot(d_r, wu_ref[:, sl], 1, 0, prec)).astype(dt)
        prod = (up * n_scr[rows, sl]).astype(_F32)
        acc = prod if acc is None else acc + prod
      mixed_ref[rows, c : c + cw] = (acc / k).astype(xdt)
  zw = z[:, ws : ws + LANES].astype(_F32)
  inj_ref[...] = (2.0 * jax.nn.sigmoid(zw / k)).astype(xdt)


def _bwd1_kernel(
    x_ref, dm_ref, z_ref, dinj_ref, g_ref, wu_ref, wut_ref, dzc_ref, n_scr, *, k, e, eps, dt, xdt, ws, inj, prec, cw, rb
):
  _norm_all(n_scr, x_ref, g_ref, k=k, e=e, eps=eps, cw=cw, rb=rb, xdt=xdt, dt=dt)
  zq = z_ref[...]
  down = _down(zq, k, dt)
  for rows in _row_blocks(n_scr.shape[0], rb):
    d_r = down[rows]
    for c in range(0, e, cw):
      dm = dm_ref[rows, c : c + cw].astype(_F32) / k
      for i in range(k):
        sl = slice(i * e + c, i * e + c + cw)
        up = jax.nn.sigmoid(_dot(d_r, wu_ref[:, sl], 1, 0, prec)).astype(dt).astype(_F32)
        # d(z_up) overwrites normed in place: each piece of normed is used only here.
        n_scr[rows, sl] = (dm * n_scr[rows, sl].astype(_F32) * up * (1.0 - up)).astype(dt)
  dd = _dot(n_scr[...], wut_ref[...], 1, 0, prec)
  zf = zq.astype(_F32) / k
  sz = jax.nn.sigmoid(zf)
  dzd = dd.astype(dt).astype(_F32) * sz * (1.0 + zf * (1.0 - sz)) / k
  if ws > 0:
    dzc_ref[:, :ws] = dzd[:, :ws].astype(dt)
  zw, dw = zf[:, ws:], dzd[:, ws:]
  si = jax.nn.sigmoid(zw)
  dzi = dinj_ref[...].astype(_F32) * 2.0 * si * (1.0 - si) / k
  col = jax.lax.broadcasted_iota(jnp.int32, dw.shape, 1) + ws
  dzc_ref[:, ws:] = jnp.where((col >= inj[0]) & (col < inj[1]), dzi, dw).astype(dt)


def _bwd2_kernel(
    x_ref, dm_ref, z_ref, dzc_ref, g_ref, wct_ref, wu_ref, dx_ref, dwu_ref, dwct_ref, dg_ref,
    dxh_scr, n_scr, dz_scr, *, k, e, eps, dt, xdt, prec, cw, rb,
):
  @pl.when(pl.program_id(1) == 0)
  def _():
    dwu_ref[...] = jnp.zeros_like(dwu_ref)
    dwct_ref[...] = jnp.zeros_like(dwct_ref)
    dg_ref[...] = jnp.zeros_like(dg_ref)

  tb = x_ref.shape[0]
  blocks = _row_blocks(tb, rb)
  rstd = [_rstd(x_ref, rows, 0, e, eps) for rows in blocks]
  down = _down(z_ref[...], k, dt)
  dzc = dzc_ref[...]
  down_t, dzc_t = down.T, dzc.T  # [R, tb]: the token-contracting weight-gradient matmuls take them untransposed
  ps = [None] * len(blocks)
  for c in range(0, e, cw):
    sl = slice(c, c + cw)
    g = g_ref[:, sl]
    dgp = None
    for b, rows in enumerate(blocks):
      xh = x_ref[rows, sl].astype(_F32) * rstd[b]
      n = (xh * g).astype(xdt).astype(dt)
      up = jax.nn.sigmoid(_dot(down[rows], wu_ref[:, sl], 1, 0, prec)).astype(dt).astype(_F32)
      dm = dm_ref[rows, sl].astype(_F32) / k
      n_scr[rows, :] = n
      dz_scr[rows, :] = (dm * n.astype(_F32) * up * (1.0 - up)).astype(dt)
      dn = dm * up + _dot(dzc[rows], wct_ref[:, sl], 1, 0, prec)
      part = jnp.sum(dn * xh, axis=0, keepdims=True)
      dgp = part if dgp is None else dgp + part
      dxh = dn * g
      dxh_scr[rows, sl] = dxh
      step = _lane_step(cw)
      for q in range(0, cw, step):
        t_ = dxh[:, q : q + step] * xh[:, q : q + step]
        ps[b] = t_ if ps[b] is None else ps[b] + t_
    dg_ref[:, sl] += dgp
    dwu_ref[:, sl] += _dot(down_t, dz_scr[...], 1, 0, prec)
    dwct_ref[:, sl] += _dot(dzc_t, n_scr[...], 1, 0, prec)
  for b, rows in enumerate(blocks):
    m = jnp.sum(ps[b], axis=-1, keepdims=True) / e
    for c in range(0, e, cw):
      sl = slice(c, c + cw)
      xh = x_ref[rows, sl].astype(_F32) * rstd[b]
      dx_ref[rows, sl] = (rstd[b] * (dxh_scr[rows, sl] - xh * m)).astype(xdt)


def _cp(sem, vmem_mb):
  return pltpu.CompilerParams(dimension_semantics=sem, vmem_limit_bytes=vmem_mb * 1024 * 1024)


def _resident(shape, interpret):
  """Whole-array block that never changes: single-buffered on TPU."""
  idx = lambda *_: (0,) * len(shape)
  if interpret:
    return pl.BlockSpec(shape, idx)
  return pl.BlockSpec(shape, idx, pipeline_mode=pl.Buffered(1))


def _pick_tb(t: int, want: int) -> int:
  tb = want
  while tb > 8 and t % tb:
    tb //= 2
  return tb


def fwd_local(x2, g, wc, wu, *, k, e, eps, dt, tb, interpret, cw=None):
  """x2 [T, k*e] -> mixed [T, e], z [T, R], inj window [T, 128]."""
  t, h = x2.shape
  big = wc.shape[1]
  ws = max(big - LANES, 0)
  xdt = x2.dtype
  cw = cw or _cw(e, FWD_CW)
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) == jnp.float32 else None
  kern = functools.partial(_fwd_kernel, k=k, e=e, eps=eps, dt=dt, xdt=xdt, ws=ws, prec=prec, cw=cw, rb=min(tb, FWD_RB))
  tok = lambda w: pl.BlockSpec((tb, w), lambda i: (i, 0))
  return pl.pallas_call(
      kern,
      grid=(t // tb,),
      in_specs=[tok(h), _resident((1, h), interpret), _resident((h, big), interpret), _resident((big, h), interpret)],
      out_specs=[tok(e), tok(big), tok(LANES)],
      out_shape=[
          jax.ShapeDtypeStruct((t, e), xdt),
          jax.ShapeDtypeStruct((t, big), dt),
          jax.ShapeDtypeStruct((t, LANES), xdt),
      ],
      scratch_shapes=[pltpu.VMEM((tb, h), dt)],
      compiler_params=_cp(("parallel",), 56),
      cost_estimate=pl.CostEstimate(
          flops=4 * t * h * big, transcendentals=t * (h + 2 * big), bytes_accessed=2 * t * (h + e + big + LANES)
      ),
      interpret=interpret,
  )(x2, g, wc, wu)


def _cw(e: int, want: int) -> int:
  """Chunk width: `want` if it divides e (lane-aligned), else e."""
  return want if e % want == 0 else e


# Tuned with the static LLO bundle count of the kernels at 24576 tokens / device, emb 2560, rank 320 (tpu7x).
# Static LLO bundle counts (tpu7x, 24576 tokens / device): forward 11.6K per 256-token step, backward pass 1 12.8K
# per 256-token step, pass 2 13.6K per 512-token step and stream -- 4.97M bundles per call in total, against 6.19M
# for whole-array expressions at 128 / 128 / 256 tokens. Row sub-blocks below the token block (rb < tb) were slower.
FWD_CW, BWD1_CW, BWD2_CW = 256, 256, 512
FWD_RB, BWD1_RB, BWD2_RB = 256, 256, 512


def bwd_local(x2, z, dm, dinj, g, wc, wu, *, k, e, eps, dt, inj, tb1, tb2, interpret, cw1=None, cw2=None):
  """Returns dx [T, k*e] and per-device float32 partial gradients d(wc) [H, R], d(wu) [R, H], d(g) [1, H]."""
  t, h = x2.shape
  big = wc.shape[1]
  ws = max(big - LANES, 0)
  xdt = x2.dtype
  cw1 = cw1 or _cw(e, BWD1_CW)
  cw2 = cw2 or _cw(e, BWD2_CW)
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) == jnp.float32 else None
  wut, wct = wu.T, wc.T  # both [R, H] / [H, R] -> natural (non-transposed) matmul operands in the kernels
  tok = lambda w: pl.BlockSpec((tb1, w), lambda i: (i, 0))
  dzc = pl.pallas_call(
      functools.partial(
          _bwd1_kernel, k=k, e=e, eps=eps, dt=dt, xdt=xdt, ws=ws, inj=inj, prec=prec, cw=cw1, rb=min(tb1, BWD1_RB)
      ),
      grid=(t // tb1,),
      in_specs=[
          tok(h), tok(e), tok(big), tok(LANES),
          _resident((1, h), interpret), _resident((big, h), interpret), _resident((h, big), interpret),
      ],
      out_specs=tok(big),
      out_shape=jax.ShapeDtypeStruct((t, big), dt),
      scratch_shapes=[pltpu.VMEM((tb1, h), dt)],
      compiler_params=_cp(("parallel",), 56),
      cost_estimate=pl.CostEstimate(
          flops=4 * t * h * big, transcendentals=t * (h + 2 * big), bytes_accessed=2 * t * (h + e + 2 * big + LANES)
      ),
      interpret=interpret,
  )(x2, dm, z, dinj, g, wu, wut)

  # Grid (stream, token block): the stream's weight slices and the float32 accumulators stay put while the token
  # blocks stream through.
  n_t = t // tb2
  dx, dwu, dwct, dg = pl.pallas_call(
      functools.partial(_bwd2_kernel, k=k, e=e, eps=eps, dt=dt, xdt=xdt, prec=prec, cw=cw2, rb=min(tb2, BWD2_RB)),
      grid=(k, n_t),
      in_specs=[
          pl.BlockSpec((tb2, e), lambda i, j: (j, i)),
          pl.BlockSpec((tb2, e), lambda i, j: (j, 0)),
          pl.BlockSpec((tb2, big), lambda i, j: (j, 0)),
          pl.BlockSpec((tb2, big), lambda i, j: (j, 0)),
          pl.BlockSpec((1, e), lambda i, j: (0, i)),
          pl.BlockSpec((big, e), lambda i, j: (0, i)),
          pl.BlockSpec((big, e), lambda i, j: (0, i)),
      ],
      out_specs=[
          pl.BlockSpec((tb2, e), lambda i, j: (j, i)),
          pl.BlockSpec((big, e), lambda i, j: (0, i)),
          pl.BlockSpec((big, e), lambda i, j: (0, i)),
          pl.BlockSpec((1, e), lambda i, j: (0, i)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((t, h), xdt),
          jax.ShapeDtypeStruct((big, h), _F32),
          jax.ShapeDtypeStruct((big, h), _F32),
          jax.ShapeDtypeStruct((1, h), _F32),
      ],
      scratch_shapes=[pltpu.VMEM((tb2, e), _F32), pltpu.VMEM((tb2, cw2), dt), pltpu.VMEM((tb2, cw2), dt)],
      compiler_params=_cp(("arbitrary", "arbitrary"), 56),
      cost_estimate=pl.CostEstimate(
          flops=8 * t * h * big, transcendentals=t * h, bytes_accessed=2 * t * (2 * h + k * (e + 2 * big))
      ),
      interpret=interpret,
  )(x2, dm, z, dzc, g, wct, wu)
  return dx, dwu, dwct.T, dg


# ---- custom VJP over the global (GSPMD) arrays; kernels run per device under shard_map ----------------------------


def _token_axes(x, sharding):
  """Returns (shmap_mesh, x PartitionSpec, axes the tokens are split over) or None when no shard_map is needed."""
  from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as bsa  # pylint: disable=g-import-not-at-top

  ctx = bsa.resolve_auto_mesh_context(sharding, probe=x)
  if not ctx.active:
    return None
  b_axes = tuple(ctx.batch_spec(x.shape[0]) or ())
  l_axes = tuple(bsa.get_length_mesh_axes(ctx.sharding)) if x.ndim >= 3 else ()
  if l_axes and x.shape[1] % math.prod(ctx.mesh.shape[a] for a in l_axes):
    l_axes = ()
  if not b_axes and not l_axes:
    return None
  P = jax.sharding.PartitionSpec
  spec = P(b_axes or None, *((l_axes or None,) if x.ndim >= 3 else ()), *([None] * (x.ndim - 2)))
  return ctx.shmap_mesh, spec, b_axes + l_axes


def _flat_pad(a, tb):
  a2 = a.reshape(-1, a.shape[-1])
  t = a2.shape[0]
  tp = _round_up(t, tb)
  return (jnp.pad(a2, ((0, tp - t), (0, 0))) if tp != t else a2), t


def _tbs(t: int) -> tuple[int, int, int]:
  """Token block sizes (forward, backward pass 1, backward pass 2) and the padded token count."""
  tp = _round_up(t, 8)
  return _pick_tb(tp, 256), _pick_tb(tp, 256), _pick_tb(tp, 512)


def _run_fwd(cfg, x, g, wc, wu):
  k, e, eps, dt, inj, sharding, interpret = cfg

  def local(xl, gl, wcl, wul):
    t = math.prod(xl.shape[:-1])
    tb = _tbs(t)[0]
    x2, t = _flat_pad(xl, tb)
    mixed, z, injw = fwd_local(x2, gl, wcl, wul, k=k, e=e, eps=eps, dt=dt, tb=tb, interpret=interpret)
    lead = xl.shape[:-1]
    return mixed[:t].reshape(*lead, e), z[:t].reshape(*lead, -1), injw[:t].reshape(*lead, -1)

  ax = _token_axes(x, sharding)
  if ax is None:
    return local(x, g, wc, wu)
  mesh, spec, _ = ax
  P = jax.sharding.PartitionSpec
  return jax.shard_map(
      local, mesh=mesh, in_specs=(spec, P(), P(), P()), out_specs=(spec, spec, spec), check_vma=False
  )(x, g, wc, wu)


def _run_bwd(cfg, x, z, dm, dinj, g, wc, wu):
  k, e, eps, dt, inj, sharding, interpret = cfg

  def local(xl, zl, dml, dinjl, gl, wcl, wul):
    t = math.prod(xl.shape[:-1])
    _, tb1, tb2 = _tbs(t)
    tbm = max(tb1, tb2)
    x2, t = _flat_pad(xl, tbm)
    z2, _ = _flat_pad(zl, tbm)
    dm2, _ = _flat_pad(dml, tbm)
    di2, _ = _flat_pad(dinjl, tbm)
    tp = x2.shape[0]
    tb1, tb2 = _pick_tb(tp, tb1), _pick_tb(tp, tb2)
    dx, dwu, dwc, dg = bwd_local(
        x2, z2, dm2, di2, gl, wcl, wul, k=k, e=e, eps=eps, dt=dt, inj=inj, tb1=tb1, tb2=tb2, interpret=interpret
    )
    return dx[:t].reshape(xl.shape), dwc[None], dwu[None], dg[None]

  ax = _token_axes(x, sharding)
  if ax is None:
    dx, dwc, dwu, dg = local(x, z, dm, dinj, g, wc, wu)
  else:
    mesh, spec, axes = ax
    P = jax.sharding.PartitionSpec
    part = P(axes, None, None)
    dx, dwc, dwu, dg = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(spec, spec, spec, spec, P(), P(), P()),
        out_specs=(spec, part, part, part),
        check_vma=False,
    )(x, z, dm, dinj, g, wc, wu)
  # One cross-device reduction per parameter.
  return dx, jnp.sum(dwc, 0), jnp.sum(dwu, 0), jnp.sum(dg, 0)


def _pack(cfg, scale, w_down, w_up, w_inject):
  k, e, _, dt, inj, _, _ = cfg
  r = w_down.shape[1]
  big = _round_up(r + k, LANES)
  h = k * e
  g = (1.0 + _replicated(scale).astype(_F32)).reshape(1, h)
  parts = [w_down.astype(dt)]
  if inj[0] > r:
    parts.append(jnp.zeros((h, inj[0] - r), dt))
  parts.append(w_inject.astype(dt))
  if big > inj[1]:
    parts.append(jnp.zeros((h, big - inj[1]), dt))
  wc = jnp.concatenate(parts, axis=1)
  wu = jnp.concatenate([w_up.astype(dt), jnp.zeros((big - r, h), dt)], axis=0)
  return g, wc, wu


def _replicated(v):
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1 or any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return v
  return jax.lax.with_sharding_constraint(v, jax.sharding.PartitionSpec())


def _fwd_impl(cfg, x, scale, w_down, w_up, w_inject):
  k = cfg[0]
  inj = cfg[4]
  g, wc, wu = _pack(cfg, scale, w_down, w_up, w_inject)
  mixed, z, injw = _run_fwd(cfg, x, g, wc, wu)
  ws = max(wc.shape[1] - LANES, 0)
  inject = injw[..., inj[0] - ws : inj[0] - ws + k]
  return (mixed, inject), (x, z, scale, w_down, w_up, w_inject)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _hc_pre_pallas(cfg, x, scale, w_down, w_up, w_inject):
  return _fwd_impl(cfg, x, scale, w_down, w_up, w_inject)[0]


def _bwd_impl(cfg, res, cts):
  k = cfg[0]
  inj = cfg[4]
  x, z, scale, w_down, w_up, w_inject = res
  d_mixed, d_inject = cts
  r = w_down.shape[1]
  g, wc, wu = _pack(cfg, scale, w_down, w_up, w_inject)
  ws = max(wc.shape[1] - LANES, 0)
  lo = inj[0] - ws
  dinj = jnp.pad(d_inject.astype(_F32), [(0, 0)] * (x.ndim - 1) + [(lo, LANES - lo - k)])
  dx, dwc, dwu, dg = _run_bwd(cfg, x, z, d_mixed.astype(x.dtype), dinj, g, wc, wu)
  d_scale = dg.reshape(scale.shape).astype(scale.dtype)
  return (
      dx,
      d_scale,
      dwc[:, :r].astype(w_down.dtype),
      dwu[:r].astype(w_up.dtype),
      dwc[:, inj[0] : inj[1]].astype(w_inject.dtype),
  )


_hc_pre_pallas.defvjp(_fwd_impl, _bwd_impl)


def hc_pre_pallas(
    x: jax.Array,
    scale: jax.Array,
    w_down: jax.Array,
    w_up: jax.Array,
    w_inject: jax.Array | None,
    *,
    hc_count: int,
    eps: float,
    dtype: Any,
    sharding: Any = None,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Pre-block mix of the gated residual: returns (mixed [..., e], inject [..., k] or None without w_inject).

  `x` is the [..., hc_count * e] residual; weights are the `nnx.Linear` kernels ([in, out]); `scale` is the
  zero-centered norm scale. Gradients flow to every argument.
  """
  from maxtext.m3.core import kernels as m3_kernels  # pylint: disable=g-import-not-at-top

  k = int(hc_count)
  h = x.shape[-1]
  e = h // k
  r = w_down.shape[1]
  if interpret is None:
    mesh = jax.sharding.get_abstract_mesh()
    interpret = not m3_kernels.is_tpu_mesh(mesh) if not mesh.empty else jax.default_backend() != "tpu"
  if not interpret and e % LANES:
    raise ValueError(f"hc_kernel=pallas needs emb_dim % {LANES} == 0 on TPU, got {e}.")
  big, inj_off, _ = layout(e, k, r)
  del big
  with_inject = w_inject is not None
  if not with_inject:
    w_inject = jnp.zeros((h, k), w_down.dtype)
  cfg = (k, e, float(eps), jnp.dtype(dtype), (inj_off, inj_off + k), sharding, bool(interpret))
  mixed, inject = _hc_pre_pallas(cfg, x, scale, w_down, w_up, w_inject)
  return mixed, (inject if with_inject else None)
