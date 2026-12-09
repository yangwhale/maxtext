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

"""Pallas TPU forward kernel for the chunked Gated DeltaNet (GDN).

One grid step processes one chunk of `chunk_size` tokens for one (batch, value head). The chunk axis is the
innermost, sequential grid axis and the (d_k, d_v) recurrent state lives in a VMEM scratch buffer, so the whole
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

# Column layout of the per-token batch features (shared by all heads), shape (b, s, NUM_BFEAT).
BF_M_IN, BF_M_OUT, BF_VALID, BF_SEG, BF_M_KEEP = 0, 1, 2, 3, 4
NUM_BFEAT = 8
# Column layout of the per-token head features, shape (b, h, s, NUM_HFEAT).
HF_BETA, HF_GC = 0, 1
NUM_HFEAT = 2


def _dot(a: jax.Array, b: jax.Array, precision, *, trans_a: bool = False, trans_b: bool = False) -> jax.Array:
  dims = (((0,) if trans_a else (1,)), ((1,) if trans_b else (0,)))
  return jax.lax.dot_general(a, b, (dims, ((), ())), precision=precision, preferred_element_type=jnp.float32)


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


def _gdn_fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    hcol_ref,
    hrow_ref,
    bcol_ref,
    brow_ref,
    o_ref,
    state_ref,
    *,
    chunk_size: int,
    precision,
):
  c = chunk_size

  @pl.when(pl.program_id(2) == 0)
  def _():
    state_ref[...] = jnp.zeros_like(state_ref)

  q = q_ref[...].astype(jnp.float32)  # (c, dk), pre-scaled by 1/sqrt(dk) and zeroed on padding
  k = k_ref[...].astype(jnp.float32)  # (c, dk), zeroed on padding
  v = v_ref[...].astype(jnp.float32)  # (c, dv)
  hcol = hcol_ref[...]  # (c, NUM_HFEAT)
  beta = hcol[:, HF_BETA : HF_BETA + 1]  # (c, 1), zeroed on padding
  gc = hcol[:, HF_GC : HF_GC + 1]  # (c, 1)
  gc_row = hrow_ref[...]  # (1, c)
  bcol = bcol_ref[...]  # (c, NUM_BFEAT)
  m_in = bcol[:, BF_M_IN : BF_M_IN + 1]
  m_out = bcol[:, BF_M_OUT : BF_M_OUT + 1]
  valid = bcol[:, BF_VALID : BF_VALID + 1]
  seg = bcol[:, BF_SEG : BF_SEG + 1]
  m_keep = bcol[0:1, BF_M_KEEP : BF_M_KEEP + 1]  # (1, 1), constant over the chunk
  seg_row = brow_ref[...]  # (1, c)
  gl = gc[c - 1 : c, :]  # (1, 1)

  row = jax.lax.broadcasted_iota(jnp.int32, (c, c), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (c, c), 1)
  same = (jnp.abs(seg - seg_row) < 0.5) & (valid > 0.5)
  causal = (row >= col) & same
  decay = jnp.exp(jnp.where(causal, gc - gc_row, -1e30))
  strict = jnp.where(row > col, decay, 0.0)

  kk = _dot(k, k, precision, trans_b=True)
  s_mat = kk * beta * strict
  inv = _unit_lower_inverse(s_mat, c)
  g_fwd = jnp.exp(gc) * m_in  # (c, 1)
  v_inv = _dot(inv, v * beta, precision)
  k_cd = _dot(inv, k * (beta * g_fwd), precision)

  state = state_ref[...]
  v_new = v_inv - _dot(k_cd, state, precision)
  qk = _dot(q, k, precision, trans_b=True)
  out = _dot(q * g_fwd, state, precision) + _dot(qk * decay, v_new, precision)
  o_ref[...] = jnp.where(valid > 0.5, out, 0.0).astype(o_ref.dtype)

  decay_last = jnp.exp(gl) * m_keep
  k_state = k * jnp.where(m_out > 0.5, jnp.exp(jnp.where(m_out > 0.5, gl - gc, -1e30)), 0.0)
  state_ref[...] = state * decay_last + _dot(k_state, v_new, precision, trans_a=True)


@functools.partial(jax.jit, static_argnames=("chunk_size", "precision", "out_dtype", "interpret"))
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
) -> jax.Array:
  """Runs the GDN chunk recurrence from a zero initial state.

  Args:
    query: (b, h_k, s, d_k) float32, scaled by 1/sqrt(d_k), zeroed on padding tokens.
    key: (b, h_k, s, d_k) float32, zeroed on padding tokens.
    value: (b, h, s, d_v) float32 (h = rep * h_k; value head i uses key head i // rep).
    hfeat: (b, h, s, NUM_HFEAT) float32 per-token head features (beta zeroed on padding, segment-local cumsum g).
    hrow: (b, h, n, 1, chunk_size) float32 segment-local cumsum g laid out as rows.
    bfeat: (b, s, NUM_BFEAT) float32 per-token boundary masks and encoded segment id.
    brow: (b, n, 1, chunk_size) float32 encoded segment id laid out as rows.

  Returns:
    (b, h, s, d_v) core output in `out_dtype`.
  """
  b, h_k, s, d_k = key.shape
  h, d_v = value.shape[1], value.shape[-1]
  rep = h // h_k
  c = chunk_size
  n = s // c
  sq = pl.squeezed
  kernel = functools.partial(_gdn_fwd_kernel, chunk_size=c, precision=precision)
  return pl.pallas_call(
      kernel,
      grid=(b, h, n),
      in_specs=[
          pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, ni: (bi, hi // rep, ni, 0)),
          pl.BlockSpec((sq, sq, c, d_k), lambda bi, hi, ni: (bi, hi // rep, ni, 0)),
          pl.BlockSpec((sq, sq, c, d_v), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, sq, c, NUM_HFEAT), lambda bi, hi, ni: (bi, hi, ni, 0)),
          pl.BlockSpec((sq, sq, sq, 1, c), lambda bi, hi, ni: (bi, hi, ni, 0, 0)),
          pl.BlockSpec((sq, c, NUM_BFEAT), lambda bi, hi, ni: (bi, ni, 0)),
          pl.BlockSpec((sq, sq, 1, c), lambda bi, hi, ni: (bi, ni, 0, 0)),
      ],
      out_specs=pl.BlockSpec((sq, sq, c, d_v), lambda bi, hi, ni: (bi, hi, ni, 0)),
      out_shape=jax.ShapeDtypeStruct((b, h, s, d_v), out_dtype),
      scratch_shapes=[pltpu.VMEM((d_k, d_v), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
      name="gdn_chunk_fwd",
  )(query, key, value, hfeat, hrow, bfeat, brow)
