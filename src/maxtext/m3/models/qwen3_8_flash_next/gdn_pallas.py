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

"""Pallas TPU forward and backward kernels for the chunked Gated DeltaNet (GDN).

One grid step processes one chunk of `chunk_size` tokens for one (batch, key head) and the `rep` value heads of
its GQA group, so q/k are loaded once and k k^T / q k^T are computed once per group. The chunk axis is the
innermost, sequential grid axis and the per-head (d_k, d_v) recurrent states live in VMEM scratch, so the whole
intra-chunk pipeline (k k^T, decay mask, unit-lower inverse, the WY-style solve, the inter-chunk state read and
the state update) runs on-chip without the HBM round trips of the per-op XLA lowering of the scan.

Math per chunk (all float32, rows i/j index tokens of the chunk, S is the state carried in from earlier chunks):
  decay[i, j]   = exp(gc_i - gc_j) on causal same-document entries (gc: segment-local cumulative log-decay), else 0
  A             = (I + beta_i * (k_i . k_j) * decay[i, j] (strictly lower))^-1
  v_inv         = A (beta * v);   k_cd = A (beta * exp(gc) * m_in * k)
  v_new         = v_inv - k_cd S
  out           = (exp(gc) * m_in * q) S + ((q k^T) * decay) v_new           (zeroed on padding tokens)
  S'            = exp(gc_last) * m_keep * S + (exp(gc_last - gc) * m_out * k)^T v_new
which is exactly the per-chunk step of `jax_chunk_gated_delta_rule` (the masks come from
`gdn_boundary.prepare_chunk_masks`; without segment ids every mask is 1 and every token is in one document).
"""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

# Column layout of the per-token batch features (shared by all heads), shape (b, s, NUM_BFEAT).
BF_M_IN, BF_M_OUT, BF_VALID, BF_SEG, BF_M_KEEP = 0, 1, 2, 3, 4
NUM_BFEAT = 8
# Column layout of the per-token head features, shape (b, h, s, NUM_HFEAT).
HF_BETA, HF_GC = 0, 1
NUM_HFEAT = 2


def _dot(a: jax.Array, b: jax.Array, precision, *, trans_a: bool = False, trans_b: bool = False) -> jax.Array:
  dims = (((0,) if trans_a else (1,)), ((1,) if trans_b else (0,)))
  return jax.lax.dot_general(a, b, (dims, ((), ())), precision=precision, preferred_element_type=jnp.float32)


def _q_scale(d_k: int) -> float:
  """1/sqrt(d_k) rounded as the float32 JAX expression `1.0 / jnp.sqrt(d_k)` rounds it."""
  return float(np.float32(1.0) / np.sqrt(np.float32(d_k)))


def _unit_lower_inverse(s_mat: jax.Array, chunk_size: int) -> jax.Array:
  """(I + s_mat)^-1 for strictly lower-triangular s_mat by bottom-up block doubling (see the JAX reference)."""
  prec = jax.lax.Precision.HIGHEST
  row = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 1)
  inv = jnp.where(row == col, 1.0, 0.0).astype(jnp.float32)
  b = 1
  while b < chunk_size:
    cross = ((row // (2 * b)) == (col // (2 * b))) & ((row // b) == (col // b) + 1)
    off = _dot(_dot(inv, jnp.where(cross, s_mat, 0.0), prec), inv, prec)
    inv = inv - jnp.where(cross, off, 0.0)
    b *= 2
  return inv


class _Chunk:
  """Per-chunk quantities shared by the value heads of one GQA group."""

  def __init__(self, q_ref, k_ref, bcol_ref, brow_ref, chunk_size, precision, scale):
    c = chunk_size
    self.c = c
    bcol = bcol_ref[...]  # (c, NUM_BFEAT)
    self.m_in = bcol[:, BF_M_IN : BF_M_IN + 1]
    self.m_out = bcol[:, BF_M_OUT : BF_M_OUT + 1]
    self.valid = bcol[:, BF_VALID : BF_VALID + 1]
    self.is_valid = self.valid > 0.5
    # q is scaled by 1/sqrt(dk) in float32; q/k are zeroed on padding tokens (as in the JAX path).
    self.q = jnp.where(self.is_valid, q_ref[...].astype(jnp.float32) * scale, 0.0)  # (c, dk)
    self.k = jnp.where(self.is_valid, k_ref[...].astype(jnp.float32), 0.0)  # (c, dk)
    seg = bcol[:, BF_SEG : BF_SEG + 1]
    self.m_keep = bcol[0:1, BF_M_KEEP : BF_M_KEEP + 1]  # (1, 1), constant over the chunk
    seg_row = brow_ref[...]  # (1, c)
    self.row = jax.lax.broadcasted_iota(jnp.int32, (c, c), 0)
    self.col = jax.lax.broadcasted_iota(jnp.int32, (c, c), 1)
    same = (jnp.abs(seg - seg_row) < 0.5) & (self.valid > 0.5)
    self.causal = (self.row >= self.col) & same
    self.kk = _dot(self.k, self.k, precision, trans_b=True)
    self.qk = _dot(self.q, self.k, precision, trans_b=True)


class _HeadFwd:
  """Forward quantities of one value head in one chunk (recomputed by the backward kernel)."""

  def __init__(self, ch: _Chunk, v, hcol, gc_row, state, precision):
    c = ch.c
    self.v = v
    self.beta = jnp.where(ch.is_valid, hcol[:, HF_BETA : HF_BETA + 1], 0.0)  # (c, 1), zeroed on padding
    self.gc = gc = hcol[:, HF_GC : HF_GC + 1]  # (c, 1) segment-local cumsum of g
    gl = gc[c - 1 : c, :]  # (1, 1)
    self.decay = jnp.exp(jnp.where(ch.causal, gc - gc_row, -1e30))
    self.strict = jnp.where(ch.row > ch.col, self.decay, 0.0)
    self.t_inv = _unit_lower_inverse(ch.kk * self.beta * self.strict, c)
    self.g_fwd = jnp.exp(gc) * ch.m_in  # (c, 1)
    self.k_g = ch.k * (self.beta * self.g_fwd)
    self.v_b = v * self.beta
    self.w = _dot(self.t_inv, self.k_g, precision)
    self.v_new = _dot(self.t_inv, self.v_b, precision) - _dot(self.w, state, precision)
    self.p = ch.qk * self.decay
    self.e = jnp.where(ch.m_out > 0.5, jnp.exp(jnp.where(ch.m_out > 0.5, gl - gc, -1e30)), 0.0)
    self.decay_last = jnp.exp(gl) * ch.m_keep
    self._ch, self._state, self._precision = ch, state, precision

  def out(self):
    return _dot(self._ch.q * self.g_fwd, self._state, self._precision) + _dot(self.p, self.v_new, self._precision)

  def next_state(self):
    k_state = self._ch.k * self.e
    return self._state * self.decay_last + _dot(k_state, self.v_new, self._precision, trans_a=True)


def _gdn_fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    hcol_ref,
    hrow_ref,
    bcol_ref,
    brow_ref,
    o_ref,
    *rest,
    chunk_size: int,
    rep: int,
    precision,
    scale: float,
    emit_states: bool,
):
  if emit_states:
    states_out_ref, state_ref = rest
  else:
    (state_ref,) = rest

  @pl.when(pl.program_id(2) == 0)
  def _():
    state_ref[...] = jnp.zeros_like(state_ref)

  ch = _Chunk(q_ref, k_ref, bcol_ref, brow_ref, chunk_size, precision, scale)
  for r in range(rep):
    state = state_ref[r]
    if emit_states:
      states_out_ref[r] = state
    hd = _HeadFwd(ch, v_ref[r].astype(jnp.float32), hcol_ref[r], hrow_ref[r], state, precision)
    o_ref[r] = jnp.where(ch.is_valid, hd.out(), 0.0).astype(o_ref.dtype)
    state_ref[r] = hd.next_state()


@functools.partial(jax.jit, static_argnames=("chunk_size", "precision", "out_dtype", "interpret", "emit_states"))
def gdn_chunk_fwd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    hfeat: jax.Array,
    hrow: jax.Array,
    bfeat: jax.Array,
    brow: jax.Array,
    *,
    chunk_size: int,
    precision=jax.lax.Precision.HIGHEST,
    out_dtype=jnp.float32,
    interpret: bool = False,
    emit_states: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Runs the GDN chunk recurrence from a zero initial state.

  Args:
    query: (b, h_k, s, d_k) (l2-normalized) queries in any float dtype; scaled by 1/sqrt(d_k) and zeroed on
      padding tokens in the kernel, in float32.
    key: (b, h_k, s, d_k) keys in any float dtype; zeroed on padding tokens in the kernel.
    value: (b, h, s, d_v) values in any float dtype (h = rep * h_k; value head i uses key head i // rep).
    hfeat: (b, h, s, NUM_HFEAT) float32 per-token head features (beta, segment-local cumsum g).
    hrow: (b, h, n, 1, chunk_size) float32 segment-local cumsum g laid out as rows.
    bfeat: (b, s, NUM_BFEAT) float32 per-token boundary masks and encoded segment id.
    brow: (b, n, 1, chunk_size) float32 encoded segment id laid out as rows.

  Returns:
    (b, h, s, d_v) core output in `out_dtype`; with `emit_states` also the float32 state entering every chunk,
    (b, h, n, d_k, d_v), which the backward kernel consumes.
  """
  b, h_k, s, d_k = key.shape
  h, d_v = value.shape[1], value.shape[-1]
  rep = h // h_k
  c = chunk_size
  n = s // c
  sq = pl.squeezed
  kernel = functools.partial(
      _gdn_fwd_kernel, chunk_size=c, rep=rep, precision=precision, scale=_q_scale(d_k), emit_states=emit_states
  )
  out_specs = pl.BlockSpec((sq, rep, c, d_v), lambda bi, hi, ni: (bi, hi, ni, 0))
  out_shape = jax.ShapeDtypeStruct((b, h, s, d_v), out_dtype)
  if emit_states:
    out_specs = [out_specs, pl.BlockSpec((sq, rep, sq, d_k, d_v), lambda bi, hi, ni: (bi, hi, ni, 0, 0))]
    out_shape = [out_shape, jax.ShapeDtypeStruct((b, h, n, d_k, d_v), jnp.float32)]
  return pl.pallas_call(
      kernel,
      grid=(b, h_k, n),
      in_specs=[
          pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, rep, c, d_v), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, rep, c, NUM_HFEAT), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, rep, sq, 1, c), lambda bi, hi, ni: (bi, hi, ni, 0, 0)),
          pl.BlockSpec((sq, c, NUM_BFEAT), lambda bi, hi, ni: (bi, ni, 0)),
          pl.BlockSpec((sq, sq, 1, c), lambda bi, hi, ni: (bi, ni, 0, 0)),
      ],
      out_specs=out_specs,
      out_shape=out_shape,
      scratch_shapes=[pltpu.VMEM((rep, d_k, d_v), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
      name="gdn_chunk_fwd",
  )(query, key, value, hfeat, hrow, bfeat, brow)


def _gdn_bwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    hcol_ref,
    hrow_ref,
    bcol_ref,
    brow_ref,
    s_ref,
    do_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    dbeta_ref,
    dgc_ref,
    ds_ref,
    *,
    chunk_size: int,
    rep: int,
    precision,
    scale: float,
):
  """One chunk of the reverse sweep, with chunk entry states read from HBM (`s_ref`)."""

  @pl.when(pl.program_id(2) == 0)
  def _():
    ds_ref[...] = jnp.zeros_like(ds_ref)

  _bwd_chunk(
      q_ref, k_ref, v_ref, hcol_ref, hrow_ref, bcol_ref, brow_ref, lambda r: s_ref[r], do_ref,
      dq_ref, dk_ref, dv_ref, dbeta_ref, dgc_ref, ds_ref,
      chunk_size=chunk_size, rep=rep, precision=precision, scale=scale,
  )


def _gdn_bwd_fused_kernel(
    q_ref,
    k_ref,
    v_ref,
    hcol_ref,
    hrow_ref,
    bcol_ref,
    brow_ref,
    do_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    dbeta_ref,
    dgc_ref,
    ds_ref,
    st_ref,
    states_ref,
    *,
    chunk_size: int,
    rep: int,
    precision,
    scale: float,
    n: int,
):
  """Backward with the chunk entry states kept in VMEM: grid steps [0, n) re-run the forward state recurrence
  and store every chunk's entry state in `states_ref`; steps [n, 2n) are the reverse sweep."""
  i = pl.program_id(2)

  @pl.when(i == 0)
  def _():
    st_ref[...] = jnp.zeros_like(st_ref)

  @pl.when(i < n)
  def _():
    ch = _Chunk(q_ref, k_ref, bcol_ref, brow_ref, chunk_size, precision, scale)
    for r in range(rep):
      state = st_ref[r]
      states_ref[i, r] = state
      hd = _HeadFwd(ch, v_ref[r].astype(jnp.float32), hcol_ref[r], hrow_ref[r], state, precision)
      st_ref[r] = hd.next_state()

  @pl.when(i == n)
  def _():
    ds_ref[...] = jnp.zeros_like(ds_ref)

  @pl.when(i >= n)
  def _():
    j = 2 * n - 1 - i
    _bwd_chunk(
        q_ref, k_ref, v_ref, hcol_ref, hrow_ref, bcol_ref, brow_ref, lambda r: states_ref[j, r], do_ref,
        dq_ref, dk_ref, dv_ref, dbeta_ref, dgc_ref, ds_ref,
        chunk_size=chunk_size, rep=rep, precision=precision, scale=scale,
    )


def _bwd_chunk(
    q_ref,
    k_ref,
    v_ref,
    hcol_ref,
    hrow_ref,
    bcol_ref,
    brow_ref,
    state_of,
    do_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    dbeta_ref,
    dgc_ref,
    ds_ref,
    *,
    chunk_size: int,
    rep: int,
    precision,
    scale: float,
):
  """Recomputes one chunk's forward from its entry state (`state_of(r)`) and backpropagates through it.

  `ds_ref[r]` carries dL/dS of value head r for the state leaving the current chunk (zero after the last chunk)
  and is updated to the state entering it. Gradients are with respect to the kernel operands (q, k, v, beta,
  segment-local cumsum g), i.e. they include the in-kernel scaling and padding masks; dq/dk are accumulated over
  the GQA group. The JAX preprocessing around the kernel is differentiated by JAX.
  """
  c = chunk_size
  dot = functools.partial(_dot, precision=precision)
  hp = jax.lax.Precision.HIGHEST
  ch = _Chunk(q_ref, k_ref, bcol_ref, brow_ref, chunk_size, precision, scale)
  q, k = ch.q, ch.k
  ones = jnp.ones((c, 128), jnp.float32)
  last = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0) == c - 1
  d_q = jnp.zeros_like(q)
  d_k = jnp.zeros_like(k)
  for r in range(rep):
    state = state_of(r)
    ds_next = ds_ref[r]
    hd = _HeadFwd(ch, v_ref[r].astype(jnp.float32), hcol_ref[r], hrow_ref[r], state, precision)
    d_out = jnp.where(ch.is_valid, do_ref[r].astype(jnp.float32), 0.0)
    k_state = k * hd.e

    d_vnew = dot(hd.p, d_out, trans_a=True) + dot(k_state, ds_next)
    ds_ref[r] = hd.decay_last * ds_next + dot(q * hd.g_fwd, d_out, trans_a=True) - dot(hd.w, d_vnew, trans_a=True)
    d_qg = dot(d_out, state, trans_b=True)
    d_gf = jnp.sum(d_qg * q, axis=1, keepdims=True)
    d_p = dot(d_out, hd.v_new, trans_b=True)
    d_qk = d_p * hd.decay
    d_decay = d_p * ch.qk
    d_q = d_q + d_qg * hd.g_fwd + dot(d_qk, k)
    d_kstate = dot(hd.v_new, ds_next, trans_b=True)
    d_e = jnp.sum(d_kstate * k, axis=1, keepdims=True)
    d_dl = jnp.sum(jnp.sum(ds_next * state, axis=1, keepdims=True), axis=0, keepdims=True)
    d_w = -dot(d_vnew, state, trans_b=True)
    d_t = dot(d_vnew, hd.v_b, trans_b=True) + dot(d_w, hd.k_g, trans_b=True)
    d_vb = dot(hd.t_inv, d_vnew, trans_a=True)
    d_kg = dot(hd.t_inv, d_w, trans_a=True)
    d_s = -_dot(_dot(hd.t_inv, d_t, hp, trans_a=True), hd.t_inv, hp, trans_b=True)
    d_s = jnp.where(ch.row > ch.col, d_s, 0.0)
    d_kk = d_s * hd.beta * hd.strict
    d_beta = jnp.sum(d_s * ch.kk * hd.strict, axis=1, keepdims=True)
    d_strict = d_s * ch.kk * hd.beta
    d_k = (
        d_k
        + dot(d_qk, q, trans_a=True)
        + d_kstate * hd.e
        + dot(d_kk, k)
        + dot(d_kk, k, trans_a=True)
        + d_kg * (hd.beta * hd.g_fwd)
    )
    d_beta = d_beta + jnp.sum(d_kg * k * hd.g_fwd, axis=1, keepdims=True) + jnp.sum(d_vb * hd.v, axis=1, keepdims=True)
    d_gf = d_gf + jnp.sum(d_kg * k * hd.beta, axis=1, keepdims=True)
    # decay[i, j] = exp(gc_i - gc_j): + row sums to gc_i, - column sums to gc_j (column sums via a ones matmul so
    # the result stays a column vector).
    d_dec = (d_decay + d_strict) * hd.decay
    col_sum = _dot(d_dec, ones, hp, trans_a=True)[:, 0:1]
    d_gc = jnp.sum(d_dec, axis=1, keepdims=True) - col_sum + d_gf * hd.g_fwd - d_e * hd.e
    d_gl = jnp.sum(d_e * hd.e, axis=0, keepdims=True) + d_dl * hd.decay_last
    d_gc = d_gc + jnp.where(last, d_gl, 0.0)
    dv_ref[r] = (d_vb * hd.beta).astype(dv_ref.dtype)
    dbeta_ref[r] = jnp.where(ch.is_valid, d_beta, 0.0)
    dgc_ref[r] = d_gc
  dq_ref[...] = jnp.where(ch.is_valid, d_q * scale, 0.0).astype(dq_ref.dtype)
  dk_ref[...] = jnp.where(ch.is_valid, d_k, 0.0).astype(dk_ref.dtype)


@functools.partial(jax.jit, static_argnames=("chunk_size", "precision", "interpret"))
def gdn_chunk_bwd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    hfeat: jax.Array,
    hrow: jax.Array,
    bfeat: jax.Array,
    brow: jax.Array,
    states: jax.Array,
    d_out: jax.Array,
    *,
    chunk_size: int,
    precision=jax.lax.Precision.HIGHEST,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Reverse sweep of `gdn_chunk_fwd`.

  Returns (dq, dk) of shape (b, h_k, s, d_k) in the dtype of query/key, dv (b, h, s, d_v) in the dtype of
  value, and float32 dbeta and dgc (b, h, s, 1).
  """
  b, h_k, s, d_k = key.shape
  h, d_v = value.shape[1], value.shape[-1]
  rep = h // h_k
  c = chunk_size
  n = s // c
  sq = pl.squeezed
  rc = lambda ni: n - 1 - ni  # reverse chunk order
  kernel = functools.partial(_gdn_bwd_kernel, chunk_size=c, rep=rep, precision=precision, scale=_q_scale(d_k))
  kv_tok = lambda d: pl.BlockSpec((sq, sq, c, d), lambda bi, hi, ni: (bi, hi, rc(ni), 0))
  grp_tok = lambda d: pl.BlockSpec((sq, rep, c, d), lambda bi, hi, ni: (bi, hi, rc(ni), 0))
  return pl.pallas_call(
      kernel,
      grid=(b, h_k, n),
      in_specs=[
          kv_tok(d_k),
          kv_tok(d_k),
          grp_tok(d_v),
          grp_tok(NUM_HFEAT),
          pl.BlockSpec((sq, rep, sq, 1, c), lambda bi, hi, ni: (bi, hi, rc(ni), 0, 0)),
          pl.BlockSpec((sq, c, NUM_BFEAT), lambda bi, hi, ni: (bi, rc(ni), 0)),
          pl.BlockSpec((sq, sq, 1, c), lambda bi, hi, ni: (bi, rc(ni), 0, 0)),
          pl.BlockSpec((sq, rep, sq, d_k, d_v), lambda bi, hi, ni: (bi, hi, rc(ni), 0, 0)),
          grp_tok(d_v),
      ],
      out_specs=[kv_tok(d_k), kv_tok(d_k), grp_tok(d_v), grp_tok(1), grp_tok(1)],
      out_shape=[
          jax.ShapeDtypeStruct((b, h_k, s, d_k), query.dtype),
          jax.ShapeDtypeStruct((b, h_k, s, d_k), key.dtype),
          jax.ShapeDtypeStruct((b, h, s, d_v), value.dtype),
          jax.ShapeDtypeStruct((b, h, s, 1), jnp.float32),
          jax.ShapeDtypeStruct((b, h, s, 1), jnp.float32),
      ],
      scratch_shapes=[pltpu.VMEM((rep, d_k, d_v), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
      name="gdn_chunk_bwd",
  )(query, key, value, hfeat, hrow, bfeat, brow, states, d_out)


# VMEM budget for the fused backward's per-chunk state stash (v7x has 64 MiB of VMEM per TensorCore).
FUSED_BWD_STATE_VMEM_BYTES = 32 * 1024 * 1024


def fused_bwd_fits(seq_len: int, chunk_size: int, rep: int, d_k: int, d_v: int) -> bool:
  return (seq_len // chunk_size) * rep * d_k * d_v * 4 <= FUSED_BWD_STATE_VMEM_BYTES


@functools.partial(jax.jit, static_argnames=("chunk_size", "precision", "interpret"))
def gdn_chunk_bwd_fused(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    hfeat: jax.Array,
    hrow: jax.Array,
    bfeat: jax.Array,
    brow: jax.Array,
    d_out: jax.Array,
    *,
    chunk_size: int,
    precision=jax.lax.Precision.HIGHEST,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Same as `gdn_chunk_bwd`, but re-runs the forward state recurrence inside the kernel and stashes the chunk
  entry states in VMEM (n * rep * d_k * d_v float32), so no state tensor goes through HBM."""
  b, h_k, s, d_k = key.shape
  h, d_v = value.shape[1], value.shape[-1]
  rep = h // h_k
  c = chunk_size
  n = s // c
  sq = pl.squeezed
  fc = lambda i: jnp.where(i < n, i, 2 * n - 1 - i)  # chunk read by step i (forward phase, then reverse)
  rc = lambda i: jnp.where(i < n, n - 1, 2 * n - 1 - i)  # chunk of q / dO / outputs (parked during phase 1)
  kernel = functools.partial(_gdn_bwd_fused_kernel, chunk_size=c, rep=rep, precision=precision, scale=_q_scale(d_k), n=n)
  kv_in = pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, i: (bi, hi, fc(i), 0))
  q_in = pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, i: (bi, hi, rc(i), 0))
  grp_in = lambda d: pl.BlockSpec((sq, rep, c, d), lambda bi, hi, i: (bi, hi, fc(i), 0))
  kv_out = pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, i: (bi, hi, rc(i), 0))
  grp_out = lambda d: pl.BlockSpec((sq, rep, c, d), lambda bi, hi, i: (bi, hi, rc(i), 0))
  stash = n * rep * d_k * d_v * 4
  return pl.pallas_call(
      kernel,
      grid=(b, h_k, 2 * n),
      in_specs=[
          q_in,
          kv_in,
          grp_in(d_v),
          grp_in(NUM_HFEAT),
          pl.BlockSpec((sq, rep, sq, 1, c), lambda bi, hi, i: (bi, hi, fc(i), 0, 0)),
          pl.BlockSpec((sq, c, NUM_BFEAT), lambda bi, hi, i: (bi, fc(i), 0)),
          pl.BlockSpec((sq, sq, 1, c), lambda bi, hi, i: (bi, fc(i), 0, 0)),
          grp_out(d_v),
      ],
      out_specs=[kv_out, kv_out, grp_out(d_v), grp_out(1), grp_out(1)],
      out_shape=[
          jax.ShapeDtypeStruct((b, h_k, s, d_k), query.dtype),
          jax.ShapeDtypeStruct((b, h_k, s, d_k), key.dtype),
          jax.ShapeDtypeStruct((b, h, s, d_v), value.dtype),
          jax.ShapeDtypeStruct((b, h, s, 1), jnp.float32),
          jax.ShapeDtypeStruct((b, h, s, 1), jnp.float32),
      ],
      scratch_shapes=[
          pltpu.VMEM((rep, d_k, d_v), jnp.float32),
          pltpu.VMEM((rep, d_k, d_v), jnp.float32),
          pltpu.VMEM((n, rep, d_k, d_v), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=stash + 24 * 1024 * 1024,
      ),
      interpret=interpret,
      name="gdn_chunk_bwd_fused",
  )(query, key, value, hfeat, hrow, bfeat, brow, d_out)
