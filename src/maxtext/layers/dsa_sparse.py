# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experimental DeepSeek sparse attention (DSA) for the Hunyuan V4 decoder in training (`dsa_sparse_attention`).

Per device (inside one shard_map over the whole mesh, all-gather context parallelism):

* indexer (full-indexer layers): the indexer key [S, 128] is gathered over the context axis and put back in
  sequence order; scores sum_h w_h * relu(q_h . k) are computed one query chunk at a time by a fused Pallas kernel
  (causal + same-segment mask from the global token index, no [T, S] mask in HBM), then `lax.top_k`; the indices
  are sorted ascending with the invalid entries (fewer visible keys than top-k) at the tail.
* union metadata (`maxtext.kernels.dsa`): built once per IndexCache group and reused by the group's layers,
  forward and backward.
* attention: the absorbed query [t, H, 576] against the gathered latent [S, 512 + 64] with the SparseCore-gather
  sparse MLA kernel (custom_vjp); the attention sink only enters the softmax denominator.
* indexer loss in the sparse stage (`indexer_loss_scaling_factor > 0`): the native KL on the selected keys only,
  teacher = head-summed attention probabilities without the sink, student =
  softmax of the indexer scores over the selected keys; the gradient reaches the indexer only.

The indexer's projections and score formula are the native `attention_mla.Indexer` ones (`project_qk`,
`head_weights`, `indexer_scores`, `indexer_use_approx_top_k`, `mla_qk_head_chunk_size`); only the evaluation is
by query chunk and returns indices. `dsa_indexer_impl='pallas'` swaps the score evaluation for a fused kernel.

Everything here is per batch row; the local batch is looped in Python (one row per device in the configs this
was written for).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
from typing import Any, Optional

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

NEG = -1.0e30  # masked indexer score (finite: keeps top_k / comparisons well defined)
M_FLOOR = -0.7 * float(np.finfo(np.float32).max)  # = sparse_mla_tc.M_FLOOR (the kernels' running-max floor)
# calculate_indexer_loss's EPS (maxtext.utils.globals.EPS) and its three places: teacher P = p / (sum p + EPS) (sum p
# over a row = the number of heads), log(P + EPS), log(Q + EPS)
# chunks of the group head's student whose staged key rows / staged dk may be alive at once (make_student_logq_layer):
# chunk i's key gather waits for chunk i - INFLIGHT's kernel; 0: no chain (the scheduler places the gathers). On
# SparseCore the student's gathers queue behind the attention's, and every chain length measured exposed them.
# Single layer, CP = 1, fused teacher, fkdq: 2 / 4 / 8 / 16 / none -> 32K 208.2 / 197.1 / 194.0 / (none) ms, 64K
# 568.3 / 543.0 / 533.2 / 526.3 / (none) (7940813a1); 128K (7f1b52b58 + combined switches) 2 / none: 1169.8 /
# 1025.0 ms, offline HBM 74.3 / 66.4 GiB
KD_STUDENT_INFLIGHT = int(__import__("os").environ.get("DSA_KD_STUDENT_INFLIGHT", 0))
# the student backward forms its log-softmax gradient in the kernel (kd_student_bwd_from_logq) instead of an XLA ds.
# Off: single layer, CP = 1, fkdq, 32K / 64K / 128K 174.9 / 445.2 / 1187.0 ms -> 173.8 / 458.8 / 1183.8 (the exp
# lands in the already VPU-bound backward kernel; the XLA form overlaps with SparseCore waits)
KD_STUDENT_DS_IN_KERNEL = bool(int(__import__("os").environ.get("DSA_KD_STUDENT_DS_IN_KERNEL", 0)))
# the student's per-block softmax statistics come from its score kernel (kd_student_fwd_stats) instead of XLA passes
KD_STUDENT_FWD_STATS = bool(int(__import__("os").environ.get("DSA_KD_STUDENT_FWD_STATS", 1)))
KD_EPS = 1e-8
_LOG_KD_EPS = math.log(KD_EPS)


def _kl_terms(teacher, logq):
  """Per-slot KL terms of calculate_indexer_loss: P (log(P + EPS) - log(Q + EPS)), Q = exp(logq)."""
  # log(Q + EPS) = logaddexp(log Q, log EPS): no exp / log round trip of Q (that alone moved a near-zero KL by 1e-3
  # relative in f32); logq <= 0 where it counts, the clamp keeps masked slots finite
  return teacher * (jnp.log(teacher + KD_EPS) - jnp.logaddexp(jnp.minimum(logq, 0.0), _LOG_KD_EPS))


# ------------------------------------------------------------------------------------------------ layout helpers
def local_token_index(t_local: int, cp: int, rank, load_balanced: bool):
  """Global (sequence-order) index of each local row. Load-balanced all-gather CP: rank r holds chunks r and
  2cp-1-r of length T / 2cp (max_utils.reorder_sequence)."""
  ar = jnp.arange(t_local, dtype=jnp.int32)
  if cp == 1:
    return ar
  if not load_balanced:
    return rank * t_local + ar
  if t_local % 2:
    raise ValueError(
        f"local_token_index: load-balanced context parallelism splits the {t_local} local rows into two"
        " chunks; the local length must be even"
    )
  c = t_local // 2
  first = rank * c + ar[:c]
  second = (2 * cp - 1 - rank) * c + ar[:c]
  return jnp.concatenate([first, second])


def gather_seq(x, axis_name: Optional[str], cp: int, load_balanced: bool, seq_axis: int = 0):
  """All-gather the local sequence shard over the context axis and restore sequence order."""
  if axis_name is None or cp == 1:
    return x
  g = jax.lax.all_gather(x, axis_name, axis=seq_axis, tiled=True)
  if load_balanced:
    from maxtext.utils import max_utils  # pylint: disable=import-outside-toplevel

    g = max_utils.reorder_sequence(tensor=g, cp_size=cp, seq_dim=seq_axis, to_contiguous=True)
  return g


def gather_kv(mi: "MeshInfo", *xs):
  """All-gathers activations [B, T, D_i] over the context axis into sequence order, as one copy per device:
  [B, CP, T, D_i] sharded (batch, context) (a replicated result would make the backward all-reduce the full
  cotangent; per-device copies keep the all-gather's own reduce-scatter). Consumers read their copy [:, 0] inside
  their shard_map (in spec `kv_spec`).

  The gathers are tied together by an optimization barrier, so in an owning layer the latent and rope key are
  gathered with the indexer key, before the indexer's top-k: issued after it, they would queue on the SparseCore
  behind the top-k (radix select) and the attention would wait for them."""

  def body(*ls):
    if len({x.dtype for x in ls}) == 1 and all(x.ndim == 3 for x in ls):
      # one all-gather of the features side by side, split after (same dtype: no cast)
      widths = [x.shape[-1] for x in ls]
      cat = jnp.concatenate(ls, axis=-1)
      g = jnp.stack([gather_seq(cat[b], mi.ctx_axis, mi.cp, mi.load_balanced) for b in range(cat.shape[0])])[:, None]
      outs = tuple(jnp.split(g, list(np.cumsum(widths)[:-1]), axis=-1))
    else:
      outs = tuple(
          jnp.stack([gather_seq(x[b], mi.ctx_axis, mi.cp, mi.load_balanced) for b in range(x.shape[0])])[:, None]
          for x in ls
      )
    return jax.lax.optimization_barrier(outs)

  fn = jax.shard_map(
      body,
      mesh=mi.mesh,
      in_specs=tuple(_p(mi.batch_axes, mi.ctx_axis, *([None] * (x.ndim - 2))) for x in xs),
      out_specs=tuple(kv_spec(mi, x.ndim + 1) for x in xs),
      check_vma=False,
  )
  return fn(*xs)


def kv_spec(mi: "MeshInfo", ndim: int):
  """Spec of a `gather_kv` result [B, CP, T, ...]."""
  return _p(mi.batch_axes, mi.ctx_axis, *([None] * (ndim - 2)))


# ------------------------------------------------------------------------------------------------ synthetic selection
# dsa_synth_select: the randomly initialised indexer selects nearly independent keys for neighbouring queries
# (union per query block close to QB * top-k), far from a trained indexer. For performance runs the top-k can be
# taken on a synthetic score with the statistics of the real Hy4-preview F layers (rho survey):
#  A * -log1p(d / D0) + B * Gumbel(key) + Gumbel(query, key) + sink bonus,
# plus 1e-6 * the indexer score so the indexer is still computed. Integer hashes are the numpy reference's.
_H1, _H2 = 0x7FEB352D, 0x846CA68B - (1 << 32)
_HG, _HS, _HT = 0x9E3779B9 - (1 << 32), 0x85EBCA6B - (1 << 32), 0xC2B2AE35 - (1 << 32)


def _hash32(x):
  """lowbias32 on int32 (wrapping multiply, logical shifts) -> int32."""
  x = x ^ jax.lax.shift_right_logical(x, 16)
  x = x * jnp.int32(_H1)
  x = x ^ jax.lax.shift_right_logical(x, 15)
  x = x * jnp.int32(_H2)
  return x ^ jax.lax.shift_right_logical(x, 16)


def _gumbel(h):
  u = (jax.lax.shift_right_logical(h, 8).astype(jnp.float32) + 0.5) * (1.0 / (1 << 24))
  return -jnp.log(-jnp.log(u))


def synth_key_bias(kpos, kseg, b):
  """[S] f32: B * Gumbel(hash(s ^ HG)) + 1e4 at a document's first token (the sink)."""
  first = jnp.concatenate([jnp.ones((1,), bool), kseg[1:] != kseg[:-1]])
  return b * _gumbel(_hash32(kpos.astype(jnp.int32) ^ jnp.int32(_HG))) + jnp.where(first, 1e4, 0.0)


# ------------------------------------------------------------------------------------------------ indexer scores
def _score_kernel(
    qmax_ref,
    q_ref,
    w_ref,
    k_ref,
    qpos_ref,
    qseg_ref,
    kseg_ref,
    *rest,
    hi,
    tk,
    synth,
    mask_value=NEG,
    count_visible=False,
    skip_past=False,
    linear_out=False,
    fp32=False,
    bits_out=False,
):
  """One (query block, key block) tile of sum_h w_h * relu(q_h . k), masked to the visible keys.

  q_ref (hi, TQ, D) bf16, w_ref (hi, TQ, 1) f32 -> broadcast per head, k_ref (TK, D) bf16, qpos_ref / qseg_ref
  (TQ, 1) int32, kseg_ref (1, TK) int32, o_ref (TQ, TK) f32. Tiles entirely past the block's last query are
  written as `mask_value` without any compute; with skip_past they are not written at all (their output block
  index is clamped to the last computed tile, so nothing is stored back: the caller only reads each row up to its
  causal length). count_visible: cnt_ref (TQ, 1) int32 accumulates each row's number of visible keys. linear_out:
  o_ref is (TQ, TK / 128, 128), so the whole [Tc, S / 128, 128] output is the row-major [Tc, S] in HBM (tiles of
  8 x 128 over the last two dims) and reads as a flat array without a relayout copy. bits_out: o_ref is int32 and
  holds the scores' f32 bit patterns (an XLA bitcast-convert of a 256 MiB chunk is a copy). fp32: q / k are float32 and
  the dot runs at HIGHEST precision (dsa_indexer_fp32_scores)."""
  rest = list(rest)
  kbias_ref = rest.pop(0) if synth is not None else None
  o_ref = rest.pop(0)
  cnt_ref = rest.pop(0) if count_visible else None
  i = pl.program_id(0)
  j = pl.program_id(1)
  k0 = j * tk
  tq = o_ref.shape[0]

  def store(x):
    if bits_out:  # the f32 bits as int32 (same bytes), read directly by the SparseCore select
      x = jax.lax.bitcast_convert_type(x, jnp.int32)
    if linear_out:
      o_ref[...] = x.reshape(o_ref.shape)
    else:
      o_ref[...] = x

  if count_visible:

    @pl.when(j == 0)
    def _():
      cnt_ref[...] = jnp.zeros(cnt_ref.shape, jnp.int32)

  if not skip_past:

    @pl.when(k0 > qmax_ref[i])
    def _():
      store(jnp.full((tq, tk), mask_value, jnp.float32))

  @pl.when(k0 <= qmax_ref[i])
  def _():
    kb = k_ref[...]
    acc = jnp.zeros((tq, tk), jnp.float32)
    for h in range(hi):
      z = jax.lax.dot_general(
          q_ref[h],
          kb,
          (((1,), (1,)), ((), ())),
          preferred_element_type=jnp.float32,
          precision=jax.lax.Precision.HIGHEST if fp32 else None,
      )
      acc = acc + jnp.maximum(z, 0.0) * w_ref[h]
    kpos = k0 + jax.lax.broadcasted_iota(jnp.int32, (1, tk), 1)
    qp = qpos_ref[...]
    vis = (kpos <= qp) & (kseg_ref[...] == qseg_ref[...])
    if synth is not None:
      a, d0 = synth
      d = (qp - kpos).astype(jnp.float32)
      pair = _hash32(kpos * jnp.int32(_HS) + qp * jnp.int32(_HT))
      acc = a * -jnp.log1p(jnp.maximum(d, 0.0) * (1.0 / d0)) + kbias_ref[...] + _gumbel(pair) + 1e-6 * acc
    if mask_value == -math.inf:
      # the ordered SparseCore select ranks raw f32 bits, where -0.0 sorts below +0.0; the native rule (and the
      # tie at a zero k-th score) compares values, so a zero score is always written as +0.0 here
      acc = jnp.where(acc == 0.0, 0.0, acc)
    store(jnp.where(vis, acc, mask_value))
    if count_visible:
      cnt_ref[...] += jnp.sum(vis.astype(jnp.int32), axis=1, keepdims=True)


def indexer_scores_pallas(
    q,
    w,
    k,
    qpos,
    qseg,
    kseg,
    *,
    tq: int,
    tk: int,
    interpret: bool = False,
    synth=None,
    kbias=None,
    mask_value: float = NEG,
    count_visible: bool = False,
    skip_past: bool = False,
    linear_out: bool = False,
    clamp_keys: bool = False,
    fp32: bool = False,
    bits_out: bool = False,
):
  """q [Tc, hi, D] bf16, w [Tc, hi] f32, k [S, D] bf16, qpos / qseg [Tc] int32, kseg [S] int32 -> [Tc, S] f32.
  synth=(A, D0) with kbias [S] f32 (synth_key_bias): the synthetic score instead (see above).

  mask_value: the score of keys that are not visible. count_visible: also return [Tc] int32, each row's number of
  visible keys. skip_past: key tiles past a query block's last position are neither read nor written (their
  output holds stale data: only for readers that stop at each row's causal length qpos + 1). linear_out: the scores
  as [Tc, S / 128, 128] (same bytes as row-major [Tc, S]: reshaping to a flat array is free). clamp_keys: skip the
  K / segment DMA of the key tiles past each query block's last position (same output). fp32: q and k in float32,
  q . k at HIGHEST precision (the aligned recipe's fp32 indexer scores, dsa_indexer_fp32_scores). bits_out: return
  the scores' f32 bit patterns as int32 (what the SparseCore select compares)."""
  cdt = jnp.float32 if fp32 else jnp.bfloat16
  q, k = q.astype(cdt), k.astype(cdt)
  tc_, hi, d = q.shape
  s = k.shape[0]
  tq = min(tq, tc_)
  tk = min(tk, s)
  if tc_ % tq or s % tk:
    raise ValueError(f"indexer scores: {tc_} queries / {s} keys not divisible by the tiles {tq} / {tk}")
  nqb, nkb = tc_ // tq, s // tk
  qmax = jnp.max(qpos.reshape(nqb, tq), axis=1).astype(jnp.int32)
  qh = jnp.transpose(q, (1, 0, 2))  # [hi, Tc, D]
  wh = jnp.transpose(w.astype(jnp.float32), (1, 0))[:, :, None]  # [hi, Tc, 1]

  def clamped(i, j, qm):  # the key tile holding the block's last query (clamped into range)
    return jnp.minimum(j, jnp.clip(qm[i] // tk, 0, nkb - 1))

  def plain(i, j, qm):
    del i, qm
    return j

  # key tiles past the block's last query are never read (no compute there), so their K / segment / bias blocks
  # need no DMA: keep the block index of the last computed tile (an unchanged block index is not fetched again)
  kj = clamped if (skip_past or clamp_keys) else plain
  oj = clamped if skip_past else plain
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=1,
      grid=(nqb, nkb),
      in_specs=[
          pl.BlockSpec((hi, tq, d), lambda i, j, qm: (0, i, 0)),
          pl.BlockSpec((hi, tq, 1), lambda i, j, qm: (0, i, 0)),
          pl.BlockSpec((tk, d), lambda i, j, qm: (kj(i, j, qm), 0)),
          pl.BlockSpec((tq, 1), lambda i, j, qm: (i, 0)),
          pl.BlockSpec((tq, 1), lambda i, j, qm: (i, 0)),
          pl.BlockSpec((1, tk), lambda i, j, qm: (0, kj(i, j, qm))),
      ]
      + ([pl.BlockSpec((1, tk), lambda i, j, qm: (0, kj(i, j, qm)))] if synth is not None else []),
      out_specs=[
          pl.BlockSpec((tq, tk // 128, 128), lambda i, j, qm: (i, oj(i, j, qm), 0))
          if linear_out
          else pl.BlockSpec((tq, tk), lambda i, j, qm: (i, oj(i, j, qm)))
      ]
      + ([pl.BlockSpec((tq, 1), lambda i, j, qm: (i, 0))] if count_visible else []),
  )
  extra = (kbias.reshape(1, s).astype(jnp.float32),) if synth is not None else ()
  if linear_out and (tk % 1024 or s % 1024):
    raise ValueError(f"indexer scores: linear_out needs key tiles and keys in multiples of 1024, got {tk} / {s}")
  out_shape = [
      jax.ShapeDtypeStruct((tc_, s // 128, 128) if linear_out else (tc_, s), jnp.int32 if bits_out else jnp.float32)
  ]
  if count_visible:
    out_shape.append(jax.ShapeDtypeStruct((tc_, 1), jnp.int32))
  out = pl.pallas_call(
      functools.partial(
          _score_kernel,
          hi=hi,
          tk=tk,
          synth=synth,
          mask_value=mask_value,
          count_visible=count_visible,
          skip_past=skip_past,
          linear_out=linear_out,
          fp32=fp32,
          bits_out=bits_out,
      ),
      grid_spec=grid_spec,
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY), vmem_limit_bytes=48 * 2**20
      ),
      interpret=interpret,
      name="dsa_indexer_scores",
  )(
      qmax,
      qh,
      wh,
      k,
      qpos.reshape(tc_, 1).astype(jnp.int32),
      qseg.reshape(tc_, 1).astype(jnp.int32),
      kseg.reshape(1, s).astype(jnp.int32),
      *extra,
  )
  if count_visible:
    return out[0], out[1][:, 0]
  return out[0]


def indexer_scores_xla(q, w, k, qpos, qseg, kseg, synth=None, kbias=None, raw=None):
  """Masked scores of one query chunk: raw [Tc, S] (the native score) if given, else computed here (materializes
  [Tc, S, hi]); visible = causal on the global index and same segment."""
  if raw is not None:
    sc = raw
  else:
    z = jnp.einsum("thd,sd->tsh", q, k, preferred_element_type=jnp.float32)
    sc = jnp.einsum("tsh,th->ts", jnp.maximum(z, 0.0), w.astype(jnp.float32))
  s = k.shape[0]
  kp = jnp.arange(s, dtype=jnp.int32)[None, :]
  qp = qpos[:, None].astype(jnp.int32)
  vis = (kp <= qp) & (kseg[None, :] == qseg[:, None])
  if synth is not None:
    a, d0 = synth
    d = (qp - kp).astype(jnp.float32)
    pair = _hash32(kp * jnp.int32(_HS) + qp * jnp.int32(_HT))
    sc = a * -jnp.log1p(jnp.maximum(d, 0.0) / d0) + kbias[None, :] + _gumbel(pair) + 1e-6 * sc
  return jnp.where(vis, sc, NEG)


def _radix_topk(scores, topk: int, implementation: str, row_lengths=None):
  """tokamax radix select: (values, indices) in arbitrary order, empty slots as (NEG, 0). row_lengths [rows]: only
  each row's first row_lengths columns take part (the rest must hold nothing selectable: causal keys past the
  query); the SparseCore select then skips them instead of scanning the whole row."""
  if implementation == "mosaic_tpu":
    # the kernel directly: the op wrapper checks the local device, which is the CPU when compiling ahead of time
    from tokamax._src.ops.topk import pallas_mosaic_tpu_kernel as tk_kernel  # pylint: disable=import-outside-toplevel

    idx, bits = tk_kernel.sparsecore_topk(
        scores=scores,
        k=topk,
        row_lengths=row_lengths,
        scheduling_group_id=None,
        stage2_scheduling_group_id=None,
        return_scores=True,
    )
  else:
    from tokamax._src.ops.topk import api as tk_topk  # pylint: disable=import-outside-toplevel

    idx, bits = tk_topk.top_k(scores, topk, return_scores=True, implementation=implementation)
  vals = jax.lax.bitcast_convert_type(bits, jnp.float32)
  sel = idx >= 0
  return jnp.where(sel, vals, NEG), jnp.where(sel, idx, 0)


def exact_topk_radix(scores, topk: int, implementation: str, row_lengths=None):
  """The native exact-top-k set (every key above the k-th score, then keys tied with it in position order) from
  tokamax's radix select (SparseCore), returned as (values, indices) in arbitrary order. On TPU `lax.top_k` is a
  full sort of each [Tc, S] row.

  The radix select is exact except where the k-th value is tied: it may pick other members of the tie. When a chunk
  has such a row, the tied rows are selected again from distinct keys: the keys above the k-th value stay on top
  and the tied ones are ranked by position (earlier first), which is the native rule."""
  vals, idx = _radix_topk(scores, topk, implementation, row_lengths)
  kth = jnp.min(vals, axis=-1, keepdims=True)
  # a tie at the boundary: more keys at or above the k-th value than k (only among visible keys)
  tie = (kth[:, 0] > NEG * 0.5) & (jnp.sum(scores >= kth, axis=-1) > topk)

  def fallback(_):
    s = scores.shape[-1]
    pos = jnp.arange(s, dtype=jnp.float32)[None, :]  # exact in f32 up to 2^24 keys
    ranked = jnp.where(scores > kth, jnp.float32(2.0 * s), jnp.where(scores == kth, -pos, NEG))
    _, i2 = _radix_topk(ranked, topk, implementation, row_lengths)
    v2 = jnp.take_along_axis(scores, i2, axis=-1)
    keep = tie[:, None]
    return jnp.where(keep, v2, vals), jnp.where(keep, i2, idx)

  vals, idx = jax.lax.cond(jnp.any(tie), fallback, lambda _: (vals, idx), None)
  return vals, idx, jnp.sum(tie, dtype=jnp.float32)


# Below this key-to-k ratio top_k does not keep the lowest index among keys tied at the k-th score (measured on
# CPU and TPU from S/k ~ 2.6 down); the selection is then rebuilt with the native exact-top-k rule.
_TIE_EXACT_RATIO = 3
# XLA scheduling groups of the pipelined indexer (score kernel of chunk i + 1 with the first select pass of chunk i).
# Two ids, alternating chunk by chunk: a pass consumes scores made under the other id, so when XLA unrolls the loop no
# group has a member feeding another member of the same group through ungrouped ops (rejected as a "gap").
_INDEXER_SCHED_GROUPS = (9301, 9302)


def _positional_tie_select(scores, cut, topk: int):
  """Selected key indices [tq, topk] ascending (s for empty slots) under the native exact-top-k rule: every key
  above the k-th score cut, then the keys equal to it in position order until k are taken; masked keys never."""
  s = scores.shape[-1]
  gt = scores > cut
  eq = scores == cut
  need = topk - jnp.sum(gt, axis=-1, keepdims=True, dtype=jnp.int32)
  sel = (gt | (eq & (jnp.cumsum(eq, axis=-1, dtype=jnp.int32) <= need))) & (scores > NEG * 0.5)
  key = jnp.where(sel, jnp.arange(s, dtype=jnp.int32)[None], s)
  return -jax.lax.top_k(-key, topk)[0]


def chunked_topk(
    q, w, k, qpos, qseg, kseg, *, topk: int, q_chunk: int, impl: str, tq: int, tk: int, synth=None, cfg=None
):
  """Indexer top-k of every local query, one query chunk at a time.

  Returns idx [t, topk] int32 ascending (invalid entries at the tail, index 0), valid [t, topk] bool and counts
  [selected, expected, tied rows, rows, check mismatches] (expected = sum over rows of min(topk, visible keys),
  equal to selected unless keys were lost; tied rows: radix-select rows whose k-th value is tied and are selected
  again, counted by the previous select only; check mismatches: dsa_topk_check)."""
  t = q.shape[0]
  s = k.shape[0]
  q_chunk = min(q_chunk, t)
  if t % q_chunk:
    raise ValueError(f"chunked_topk: {t} queries not divisible by the query chunk {q_chunk}")
  n = t // q_chunk
  # the selection is discrete: no gradient flows into the scores (only the KD student, computed separately)
  q, w, k = jax.lax.stop_gradient(q), jax.lax.stop_gradient(w), jax.lax.stop_gradient(k)
  kbias = None
  if synth is not None:  # synth = (A, B, D0)
    kbias = synth_key_bias(jnp.arange(s, dtype=jnp.int32), kseg, synth[1])
    synth = (synth[0], synth[2])
  approx = cfg is not None and getattr(cfg, "indexer_use_approx_top_k", False)
  topk_impl = getattr(cfg, "dsa_topk_impl", "lax") if cfg is not None else "lax"
  ordered = cfg is not None and getattr(cfg, "dsa_topk_ordered", False)
  check = ordered and getattr(cfg, "dsa_topk_check", False)
  row_lengths = cfg is not None and getattr(cfg, "dsa_topk_row_lengths", False)
  pipeline = cfg is not None and getattr(cfg, "dsa_indexer_pipeline", False)
  fp32 = cfg is not None and getattr(cfg, "dsa_indexer_fp32_scores", False)
  skip = ordered and cfg is not None and getattr(cfg, "dsa_topk_skip_replay", False)
  if ordered and (impl not in ("pallas", "pallas_interpret") or approx or topk % 16 or s % 16 or topk > s):
    raise ValueError(
        f"chunked_topk: the ordered select needs the Pallas scores, an exact top-k and multiples of 16"
        f" (impl={impl}, approx={approx}, topk={topk}, keys={s})"
    )

  # ordered select: the scores leave the kernel as [Tc, S / 128, 128], which is row-major [Tc, S] in HBM, so the
  # SparseCore select reads them flat without the relayout copy a tiled [Tc, S] needs
  linear = ordered and s % 1024 == 0 and min(tk, s) % 1024 == 0
  # pipelined SparseCore select: the next chunk's scores and this chunk's first select pass share a scheduling group,
  # so the scheduler issues the score kernel while that pass runs instead of after it
  grouped = pipeline and ordered and topk_impl == "tokamax" and getattr(cfg, "dsa_indexer_pipeline_group", True)
  # the SparseCore select compares raw f32 bits: the score kernel writes them as int32 (an XLA bitcast-convert of the
  # chunk would be a 256 MiB copy, and nothing outside the scheduling group sits between kernel and select)
  as_bits = linear and topk_impl == "tokamax"

  def score(qc, wc, pc, sc):
    """[Tc, S] f32 scores of one chunk ([Tc, S / 128, 128] when linear) and [Tc] int32 visible keys per row
    (ordered select only, else zeros)."""
    if ordered:
      scores, vis = indexer_scores_pallas(
          qc,
          wc,
          k,
          pc,
          sc,
          kseg,
          tq=tq,
          tk=tk,
          interpret=impl == "pallas_interpret",
          synth=synth,
          kbias=kbias,
          mask_value=-jnp.inf,
          count_visible=True,
          skip_past=row_lengths,
          linear_out=linear,
          clamp_keys=True,
          fp32=fp32,
          bits_out=as_bits,
      )
      return scores, vis
    if impl == "pallas":
      scores = indexer_scores_pallas(qc, wc, k, pc, sc, kseg, tq=tq, tk=tk, synth=synth, kbias=kbias, fp32=fp32)
    elif impl == "pallas_interpret":
      scores = indexer_scores_pallas(
          qc, wc, k, pc, sc, kseg, tq=tq, tk=tk, interpret=True, synth=synth, kbias=kbias, fp32=fp32
      )
    elif impl == "native":
      from maxtext.layers import attention_mla  # pylint: disable=import-outside-toplevel

      if getattr(cfg, "dsa_indexer_fp32_scores", False):  # as the aligned recipe's fp32 indexer scores
        raw = attention_mla.indexer_scores(
            qc[None].astype(jnp.float32),
            k[None].astype(jnp.float32),
            wc[None].astype(jnp.float32),
            getattr(cfg, "mla_qk_head_chunk_size", 0),
            "highest",
        )[0].astype(jnp.float32)
      else:
        raw = attention_mla.indexer_scores(
            qc[None], k[None], wc[None], getattr(cfg, "mla_qk_head_chunk_size", 0), cfg.matmul_precision
        )[0].astype(jnp.float32)
      scores = indexer_scores_xla(qc, wc, k, pc, sc, kseg, synth=synth, kbias=kbias, raw=raw)
    else:
      scores = indexer_scores_xla(qc, wc, k, pc, sc, kseg, synth=synth, kbias=kbias)
    return scores, jnp.zeros((qc.shape[0],), jnp.int32)

  def select_previous(scores, pc, use_row_lengths):
    """The radix / lax select on NEG-masked scores, then the positional tie repair and the ascending sort."""
    ties = jnp.zeros((), jnp.float32)  # rows whose k-th value is tied (radix select: selected again)
    if approx:
      vals, idx = jax.lax.approx_max_k(scores, k=topk, recall_target=cfg.indexer_approx_top_k_recall)
    elif topk_impl in ("tokamax", "tokamax_xla"):
      impl_ = "xla" if topk_impl == "tokamax_xla" else "mosaic_tpu"
      # causal: a query sees no key past its own position, so its row is only that long (the select skips the rest)
      rl = jnp.clip(pc + 1, 0, s).astype(jnp.int32) if use_row_lengths else None
      vals, idx, ties = exact_topk_radix(scores, topk, impl_, rl if impl_ == "mosaic_tpu" else None)
    else:
      vals, idx = jax.lax.top_k(scores, topk)
    if s < _TIE_EXACT_RATIO * topk and not approx:
      # the k-th value is the smallest selected one (the radix select returns its values in arbitrary order)
      key = _positional_tie_select(scores, jnp.min(vals, axis=-1, keepdims=True), topk)
    else:
      valid = vals > NEG * 0.5
      key = jnp.sort(jnp.where(valid, idx, s).astype(jnp.int32), axis=-1)
    valid = key < s
    return jnp.where(valid, key, 0), valid, ties

  def select(scores, vis, pc, group=None):
    rows = jnp.float32(scores.shape[0])
    if not ordered:
      idx, valid, ties = select_previous(scores, pc, row_lengths)
      # health check: selected vs expected (min(k, visible keys)) per chunk
      want = jnp.sum(jnp.minimum(jnp.sum(scores > NEG * 0.5, axis=-1), topk), dtype=jnp.float32)
      return idx, valid, jnp.stack([jnp.sum(valid, dtype=jnp.float32), want, ties, rows, jnp.float32(0)])
    from maxtext.kernels.dsa import sc_topk  # pylint: disable=import-outside-toplevel

    rl = jnp.clip(pc + 1, 0, s).astype(jnp.int32) if row_lengths else None
    rows_ = scores.shape[0]
    if skip:
      # dsa_topk_skip_replay: no select (the replayed selection replaces it). One element of the scores feeds the
      # statistics, so the score kernel stays in the program
      first = scores.reshape(-1)[:1]
      alive = jnp.sum((first == jnp.asarray(1, first.dtype)).astype(jnp.float32))
      want = jnp.sum(jnp.minimum(vis, topk), dtype=jnp.float32)
      zeros = jnp.zeros((rows_, topk), jnp.int32)
      return zeros, zeros > 0, jnp.stack([jnp.float32(0), want, alive, rows, jnp.float32(0)])
    if topk_impl == "tokamax":  # f32 scores or their i32 bits (as_bits)
      raw = sc_topk.sparsecore_topk_ordered(scores, topk, rl, shape=(rows_, s), scheduling_group_id=group)
    else:  # tokamax_xla: the same contract in plain JAX (CPU)
      raw = sc_topk.topk_ordered_reference(scores.reshape(rows_, s), topk, rl)
    valid = raw >= 0
    idx = jnp.where(valid, raw, 0)
    want = jnp.sum(jnp.minimum(vis, topk), dtype=jnp.float32)
    ties = mism = jnp.float32(0)
    if check:
      flat = scores.reshape(rows_, s)
      flat = jax.lax.bitcast_convert_type(flat, jnp.float32) if as_bits else flat
      # the previous select reads whole rows: columns past a row's causal length (never written with
      # dsa_topk_row_lengths, the ordered select does not read them) are masked by position here
      seen = flat > -jnp.inf
      if row_lengths:
        seen = seen & (jnp.arange(s, dtype=jnp.int32)[None, :] <= pc[:, None])
      idx_p, valid_p, ties = select_previous(jnp.where(seen, flat, NEG), pc, False)
      mism = jnp.sum((idx != idx_p) | (valid != valid_p), dtype=jnp.float32)
    return idx, valid, jnp.stack([jnp.sum(valid, dtype=jnp.float32), want, ties, rows, mism])

  xs = (
      q.reshape(n, q_chunk, *q.shape[1:]),
      w.reshape(n, q_chunk, w.shape[-1]),
      qpos.reshape(n, q_chunk),
      qseg.reshape(n, q_chunk),
  )
  if pipeline and n > 1:
    # chunk i's select (SparseCore) has no dependence on chunk i + 1's scores (TensorCore): one loop step issues both.
    # The loop runs over pairs of chunks so the two halves can use alternating scheduling groups.
    def grp(j):
      return _INDEXER_SCHED_GROUPS[j] if grouped else None

    def score_in(j, x):
      if not grouped:
        return score(*x)
      with xla_metadata.set_xla_metadata(_scheduling_group_id=grp(j)):
        return score(*x)

    def step(carry, x2):
      sc_cur, vis_cur, pc_cur = carry
      xa = jax.tree.map(lambda z: z[0], x2)
      xb = jax.tree.map(lambda z: z[1], x2)
      sc_a, vis_a = score_in(0, xa)
      out0 = select(sc_cur, vis_cur, pc_cur, grp(0))
      sc_b, vis_b = score_in(1, xb)
      out1 = select(sc_a, vis_a, xa[2], grp(1))
      return (sc_b, vis_b, xb[2]), jax.tree.map(lambda a, b: jnp.stack([a, b]), out0, out1)

    first = jax.tree.map(lambda x: x[0], xs)
    rest = n - 1
    pairs = rest // 2
    carry = (*score(*first), first[2])
    outs = []
    if pairs:
      x2 = jax.tree.map(lambda x: x[1 : 1 + 2 * pairs].reshape(pairs, 2, *x.shape[1:]), xs)
      carry, o = jax.lax.scan(step, carry, x2)
      outs.append(jax.tree.map(lambda z: z.reshape(2 * pairs, *z.shape[2:]), o))
    if rest % 2:  # one chunk left after the pairs: score it, select the carried one (no group outside the loop)
      x_l = jax.tree.map(lambda x: x[n - 1], xs)
      sc_l, vis_l = score(*x_l)
      outs.append(jax.tree.map(lambda z: z[None], select(*carry)))
      carry = (sc_l, vis_l, x_l[2])
    outs.append(jax.tree.map(lambda z: z[None], select(*carry)))
    idx, valid, cnt = (jnp.concatenate(z) for z in zip(*outs))
  else:

    def one(args):
      qc, wc, pc, sc = args
      return select(*score(qc, wc, pc, sc), pc)

    idx, valid, cnt = jax.lax.map(one, xs)
  return idx.reshape(t, topk), valid.reshape(t, topk), jnp.sum(cnt, axis=0)


# ------------------------------------------------------------------------------------------------ union metadata
def segment_capacity(t: int, cfg, cap_frac=None) -> int:
  """Static segment capacity per query chunk (a multiple of 16); cap_frac overrides dsa_cap_frac (replay program)."""
  qb, seg, nchunk = cfg.dsa_qb, cfg.dsa_seg, cfg.dsa_num_chunks
  nb_c = t // qb // nchunk
  prior = cfg.dsa_seg_prior if cfg.dsa_seg_prior > 0 else 3.0 * cfg.indexer_topk / seg + 1.0
  # never more than every block's worst case (qb * topk keys, plus partial segments)
  worst = -(-qb * cfg.indexer_topk // seg) + 1
  per_block = min(prior * (cfg.dsa_cap_frac if cap_frac is None else cap_frac), worst)
  cap = max(16, -(-int(math.ceil(nb_c * per_block)) // 16) * 16)
  # SparseCore takes tensors of at most 16 GiB: the backward's f32 partial dL rows are [cap * seg, 640]
  sc_max = (16 * 2**30) // (seg * 640 * 4) // 16 * 16
  return min(cap, sc_max)


def build_metas(idx, valid, num_keys: int, heads: int, t: int, cfg, cap_frac=None):
  """(per-chunk tables, overflow flag per chunk, segments the fullest chunk needs, capacity) of one sequence's
  selection, with the configured capacity."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  cap = segment_capacity(t, cfg, cap_frac)
  metas, over, need = S4.chunk_metas_fast(
      idx,
      valid,
      num_keys,
      heads,
      num_chunks=cfg.dsa_num_chunks,
      seg=cfg.dsa_seg,
      qb=cfg.dsa_qb,
      cap=cap,
      return_need=True,
      keep_every_block=getattr(cfg, "dsa_keep_every_block", True),
  )
  return metas, over, need, cap


# ------------------------------------------------------------------------------------------------ attention
def scatter_groups(cfg) -> int:
  """Backward dKV scatter-add calls per layer: dsa_scatter_chunks_per_call query chunks share one call (default 1:
  one call per chunk). Fewer calls read / write the f32 accumulator fewer times but keep more partial dL rows alive."""
  k = max(1, int(getattr(cfg, "dsa_scatter_chunks_per_call", 1) or 1))
  return -(-cfg.dsa_num_chunks // k)


@functools.lru_cache(maxsize=None)
def _kernel_fn(heads: int, scatter_groups: int, zero_dropped: bool = False, lane_stats: bool = False):  # pylint: disable=redefined-outer-name
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  return S4.make_sparse_mla_v4(
      heads,
      keep_staging=False,
      scatter_groups=scatter_groups,
      reverse_bwd=True,
      residual_name="dsa_residuals",
      return_lse=True,
      zero_dropped=zero_dropped,
      lane_stats=lane_stats,
  )


def sparse_attention_ref(q_abs, c, k_pe, sink, idx, valid):
  """XLA reference of the kernel (o [t, H, 512], lse [t, H] with the sink), autodiff gradients."""
  # f32 before the gather: its transpose is a scatter-add over the queries that picked a key (bf16 would round each add)
  lat = jnp.concatenate([c, k_pe], axis=-1).astype(jnp.float32)  # [S, 576]
  g = jnp.take(lat, idx, axis=0)  # [t, k, 576]
  z = jnp.einsum("thc,tkc->thk", q_abs.astype(jnp.float32), g, preferred_element_type=jnp.float32)
  z = jnp.where(valid[:, None, :], z, -jnp.inf)
  sink32 = sink[None, :].astype(jnp.float32)
  # the kernel's guards: the running max starts at a finite floor (a -inf sink with a row selecting no key must not give
  # exp(-inf + inf)), and a row with nothing in its denominator gets o = 0 and lse = m (finite)
  m = jnp.maximum(jnp.max(z, axis=-1), jnp.maximum(sink32, M_FLOOR))
  p = jnp.exp(z - m[..., None])
  den = jnp.sum(p, axis=-1) + jnp.exp(sink32 - m)
  pos = den > 0
  den1 = jnp.where(pos, den, 1.0)
  o = jnp.einsum("thk,tkc->thc", p / den1[..., None], g[..., :512])
  lse = jnp.where(pos, m + jnp.log(den1), m)
  mx = jnp.max(z, axis=-1)  # max logit over the selected keys, without the sink (QK-Clip)
  return o.astype(q_abs.dtype), jax.lax.stop_gradient(lse), jax.lax.stop_gradient(mx)


def sparse_attention_ref_chunked(q_abs, c, k_pe, sink, idx, valid, *, chunk: int = 256):
  """Fallback without the SparseCore kernel (`dsa_attention_impl='ref'`): the reference one query chunk at a time
  (rematerialized per chunk), so memory is O(chunk * top-k) instead of O(t * top-k). Slow; for correctness only."""
  t = q_abs.shape[0]
  chunk = min(chunk, t)
  n = t // chunk

  def body(_, xs):
    qa, ic, vc = xs
    return None, sparse_attention_ref(qa, c, k_pe, sink, ic, vc)

  _, (o, lse, mx) = jax.lax.scan(
      jax.checkpoint(body),
      None,
      (q_abs.reshape(n, chunk, *q_abs.shape[1:]), idx.reshape(n, chunk, -1), valid.reshape(n, chunk, -1)),
  )
  return o.reshape(q_abs.shape[:2] + (512,)), lse.reshape(q_abs.shape[:2]), mx.reshape(q_abs.shape[:2])


@functools.lru_cache(maxsize=None)
def _tc_kernel_fn(heads: int):
  """Fallback on TensorCore only (`dsa_attention_impl='tc'`, the v2 kernel: the packed latent stays in VMEM, so it
  fits only for short sequences, about 32K keys). Returns (o, lse)."""
  from maxtext.kernels.dsa import meta as meta_lib  # pylint: disable=import-outside-toplevel
  from maxtext.kernels.dsa import sparse_mla_tc as tc  # pylint: disable=import-outside-toplevel

  @jax.custom_vjp
  def f(q_abs, c, k_pe, sink, meta_f, meta_b):
    return _fwd(q_abs, c, k_pe, sink, meta_f, meta_b)[0]

  def _fwd(q_abs, c, k_pe, sink, meta_f, meta_b):
    lat = meta_lib.pack_latent(c, k_pe)
    o32, lse = tc.sparse_mla_fwd_v2(q_abs, lat, sink, meta_f, heads=heads, out_f32=True)
    out = o32.astype(q_abs.dtype)
    out = checkpoint_name(out, "dsa_residuals")
    lse = checkpoint_name(lse, "dsa_residuals")
    return (out, lse), (q_abs, lat, sink, out, lse, meta_b)

  def _bwd(res, g):
    q_abs, lat, sink, o, lse, meta_b = res
    do = g[0]
    delta = jnp.sum(do.astype(jnp.float32) * o.astype(jnp.float32), axis=-1)
    dq, dlat = tc.sparse_mla_bwd_v2(q_abs, lat, meta_b, lse, delta, do, heads=heads)
    dsink = tc.sink_grad(sink, lse, delta)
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


# ------------------------------------------------------------------------------------------------ KD (selected keys)
def kd_loss_selected(q_abs, c, k_pe, sink, lse, qi, wi, ki, idx, valid, *, chunk: int):
  """Sparse KD of one F layer (per device rows): sum over local rows of KL(teacher || student) on the selected keys.

  Teacher (no gradient): P(t, s) = sum_h softmax_s(z_h(t, s)) / H over the selected keys, without the sink.
  Student: softmax over the selected keys of the indexer score sum_j w_j relu(qi_j . ki(s)); its gradient reaches
  qi, wi, ki. Per query chunk (scan), gathering the selected latent / indexer-key rows (the transitional algorithm
  A of design 01)."""
  t, h, _ = q_abs.shape
  topk = idx.shape[1]
  n = t // chunk
  del sink, lse  # the teacher's lse without the sink is the logsumexp of z over the selected keys (computed below):
  # deriving it from the kernel's lse with the sink cancels when the sink dominates a head
  lat = jnp.concatenate([c, k_pe], axis=-1)
  ki32 = ki.astype(jnp.float32)

  def body(acc, xs):
    qa, qic, wic, ic, vc = xs
    g = jnp.take(lat, ic, axis=0)  # [chunk, k, 576]
    z = jnp.einsum("thc,tkc->thk", qa, g, preferred_element_type=jnp.float32)
    z = jnp.where(vc[:, None, :], z, -jnp.inf)
    p = jax.nn.softmax(z, axis=-1)  # per head over the selected keys, without the sink
    teacher = jax.lax.stop_gradient(jnp.where(vc, jnp.sum(p, axis=1) / (h + KD_EPS), 0.0))  # [chunk, k]
    kk = jnp.take(ki32, ic, axis=0)  # [chunk, k, D] (f32: the scatter-add of dk accumulates in f32)
    a = jnp.einsum("tjd,tkd->tjk", qic.astype(jnp.float32), kk)
    score = jnp.einsum("tjk,tj->tk", jax.nn.relu(a), wic.astype(jnp.float32))
    score = jnp.where(vc, score, -jnp.inf)
    logq = jax.nn.log_softmax(score, axis=-1)
    kl = jnp.where(vc, _kl_terms(teacher, logq), 0.0)
    return acc + jnp.sum(kl), None

  xs = (
      q_abs.reshape(n, chunk, h, -1),
      qi.reshape(n, chunk, *qi.shape[1:]),
      wi.reshape(n, chunk, wi.shape[-1]),
      idx.reshape(n, chunk, topk),
      valid.reshape(n, chunk, topk),
  )
  total, _ = jax.lax.scan(jax.checkpoint(body), jnp.zeros((), jnp.float32), xs)
  return total


def block_union(idx, valid, num_keys: int, qb: int, cap: int):
  """Union of the selected keys of every query block of qb rows.

  Returns (keys [NB, cap] ascending, num_keys in empty slots; member [NB, qb, cap] whether row q of the block selected
  slot j; dropped: number of (block, key) pairs past cap; pairs: number of (block, key) pairs)."""
  t, k = idx.shape
  nb = t // qb
  key = jnp.where(valid, idx, num_keys).astype(jnp.int32).reshape(nb, qb * k)
  row = jnp.broadcast_to((jnp.arange(qb * k, dtype=jnp.int32) // k)[None], key.shape)
  key, row = jax.lax.sort((key, row), dimension=1, num_keys=1)
  live = key < num_keys
  first = live & jnp.concatenate([jnp.ones((nb, 1), bool), key[:, 1:] != key[:, :-1]], axis=1)
  pos = jnp.cumsum(first, axis=1, dtype=jnp.int32) - 1
  keep = live & (pos < cap)
  b = jnp.broadcast_to(jnp.arange(nb, dtype=jnp.int32)[:, None], key.shape)
  slot = jnp.where(first & keep, pos, cap)  # out of range -> dropped
  keys = jnp.full((nb, cap), num_keys, jnp.int32).at[b, slot].set(key, mode="drop")
  member = jnp.zeros((nb, qb, cap), bool).at[b, row, jnp.where(keep, pos, cap)].set(True, mode="drop")
  dropped = jnp.sum(first & ~keep)
  return keys, member, dropped, jnp.sum(first)


def kd_loss_union(q_abs, c, k_pe, qi, wi, ki, idx, valid, *, qb: int, cap: int, group: int):
  """Sparse KD of one F layer (per device rows), same loss as kd_loss_selected, computed per query block over the
  union of the block's selected keys: the union rows are gathered once per block (not once per query) and the
  teacher / student scores are dense block matmuls masked to each row's own selection. Returns (sum of the rows' KL,
  (block, key) pairs left out by the cap, all (block, key) pairs)."""
  t, h, _ = q_abs.shape
  s = c.shape[0]
  nb = t // qb
  keys, member, dropped, pairs = block_union(idx, valid, s, qb, cap)
  lat = jnp.concatenate([c, k_pe], axis=-1)
  ki32 = ki.astype(jnp.float32)
  ng = nb // group

  def body(acc, xs):
    qa, qic, wic, kg, mg = xs  # [g, qb, h, 576], [g, qb, hi, D], [g, qb, hi], [g, cap], [g, qb, cap]
    rows = jnp.minimum(kg, s - 1)
    lu = jnp.take(lat, rows, axis=0)  # [g, cap, 576]
    z = jnp.einsum("gqhc,guc->gqhu", qa, lu, preferred_element_type=jnp.float32)
    z = jnp.where(mg[:, :, None, :], z, -jnp.inf)
    has = jnp.any(mg, axis=-1)  # rows with at least one selected key
    p = jax.nn.softmax(jnp.where(has[:, :, None, None], z, 0.0), axis=-1)
    teacher = jax.lax.stop_gradient(jnp.where(mg, jnp.sum(p, axis=2) / (h + KD_EPS), 0.0))  # [g, qb, cap]
    ku = jnp.take(ki32, rows, axis=0)  # [g, cap, D]
    a = jnp.einsum("gqjd,gud->gqju", qic.astype(jnp.float32), ku)
    score = jnp.einsum("gqju,gqj->gqu", jax.nn.relu(a), wic.astype(jnp.float32))
    score = jnp.where(mg, score, -jnp.inf)
    logq = jax.nn.log_softmax(jnp.where(has[..., None], score, 0.0), axis=-1)
    kl = jnp.where(mg, _kl_terms(teacher, logq), 0.0)
    return acc + jnp.sum(kl), None

  xs = (
      q_abs.reshape(ng, group, qb, h, -1),
      qi.reshape(ng, group, qb, *qi.shape[1:]),
      wi.reshape(ng, group, qb, wi.shape[-1]),
      keys.reshape(ng, group, cap),
      member.reshape(ng, group, qb, cap),
  )
  total, _ = jax.lax.scan(jax.checkpoint(body), jnp.zeros((), jnp.float32), xs)
  return total, dropped, pairs


def kd_union_cap(cfg, num_keys: int) -> int:
  # default: every key a block can select (exact); a smaller static cap trades exactness for memory and time
  cap = getattr(cfg, "dsa_kd_union_cap", 0) or min(num_keys, cfg.dsa_qb * cfg.indexer_topk)
  return -(-cap // 128) * 128


# ------------------------------------------------------------------------------------------------ shard_map wrappers
@dataclasses.dataclass(frozen=True)
class MeshInfo:
  mesh: Any
  batch_axes: Any  # PartitionSpec entry of the batch dim
  ctx_axis: Optional[str]
  cp: int
  load_balanced: bool
  all_axes: tuple


def _p(*a):
  return jax.sharding.PartitionSpec(*a)


def _rank(mi: MeshInfo):
  return jax.lax.axis_index(mi.ctx_axis) if (mi.ctx_axis is not None and mi.cp > 1) else 0


def _configure_kernels(cfg):
  """Process-wide settings of the SparseCore kernels, read when they are traced (metadata and kernels alike)."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  S4.SC_CORES = int(getattr(cfg, "dsa_sc_cores", 0) or S4.SC_CORES)
  S4.INPLACE_SCATTER = bool(getattr(cfg, "dsa_scatter_inplace", False))
  S4.PREFETCH_SCATTER = bool(getattr(cfg, "dsa_scatter_prefetch", False))
  S4.VEC_SCATTER = bool(getattr(cfg, "dsa_scatter_vec", False))
  S4.FENCE_SCATTER = bool(getattr(cfg, "dsa_scatter_fence", False))
  S4.SCATTER_LOAD_SLOTS = int(getattr(cfg, "dsa_scatter_load_slots", 4) or 4)
  from maxtext.kernels.dsa import sc_topk as _sc_topk  # pylint: disable=import-outside-toplevel

  _sc_topk.ROTATE_ROWS = bool(getattr(cfg, "dsa_topk_rotate_rows", True))
  _sc_topk.FUSE_TAKE = bool(getattr(cfg, "dsa_topk_fuse_take", True))
  S4.GATHER_STREAMS = int(getattr(cfg, "dsa_gather_streams", 1) or 1)
  if int(getattr(cfg, "dsa_inflight", 0) or 0) > 0:
    S4.INFLIGHT = int(cfg.dsa_inflight)
  S4.GATHER_SLOTS = bool(getattr(cfg, "dsa_bwd_gather_slots", False))
  S4.FWD_GATHER_SLOTS = bool(getattr(cfg, "dsa_fwd_gather_slots", False))
  us = tuple(getattr(cfg, "dsa_kernel_cost_us", ()) or ())
  S4.COST = (float(us[0]), float(us[1])) if len(us) == 2 else None
  S4.TEACHER_IN_BWD = bool(getattr(cfg, "dsa_kd_teacher_in_bwd", False))
  S4.KD_BWD_GATE = bool(getattr(cfg, "dsa_kd_bwd_gate", True))
  S4.KD_STUDENT_DK_T = bool(getattr(cfg, "dsa_kd_student_dk_transpose", False))
  S4.LSE_NS_OWN_MAX = bool(getattr(cfg, "dsa_kd_lse_ns_own_max", False))


_STATS_DEFERRED_SCOPE = []


@contextlib.contextmanager
def stats_deferred_scope():
  """dsa_stats_deferred applies to the owning layers traced inside this scope: the scanned IndexCache groups
  of the decoder, whose per-layer reductions sit inside the layer loop. The unscanned layers keep their psums,
  which XLA already merges into the step's end-of-step all-reduce (removing them would regroup that combined
  all-reduce and with it the summation order of unrelated sums, e.g. the optimizer's)."""
  _STATS_DEFERRED_SCOPE.append(True)
  try:
    yield
  finally:
    _STATS_DEFERRED_SCOPE.pop()


def stats_deferred(cfg) -> bool:
  """dsa_stats_deferred is on for the owning layer being traced (kernel attention, inside stats_deferred_scope)."""
  return (
      bool(getattr(cfg, "dsa_stats_deferred", False))
      and cfg.dsa_attention_impl == "kernel"
      and bool(_STATS_DEFERRED_SCOPE)
  )


def meta_rows(meta, nb_c: int, qb: int):
  """Queries of one chunk with a selected key in its segment table (some live segment of the query's block holds
  it): the `rows` of the KD student (_logq_from_scores / _logq_from_stats count the (block, query) pairs whose
  softmax sum is positive, i.e. that have a selected slot), from the table alone. f32 scalar."""
  valid, live = _chunk_valid(meta, qb)
  gid = jnp.where(live, meta.seg_group, nb_c)  # dead segments go to an extra block
  has = jax.ops.segment_max(jnp.any(valid, axis=-1).astype(jnp.int32), gid, num_segments=nb_c + 1)  # [NB_c + 1, QB]
  return jnp.sum((has[:nb_c] > 0).astype(jnp.float32))


def indexer_and_meta(
    mi: MeshInfo, cfg, heads: int, qi, wi, ki, seg, tag: str = "", cap_frac=None, ki_full=False, return_rows=False
):
  """qi [B, T, hi, D], wi [B, T, hi], ki [B, T, D], seg [B, T] (global, sharded like the activations; with ki_full
  ki is already gathered by `gather_kv`) -> (idx [B, T, k], valid [B, T, k], metas with a leading device axis,
  stats). dsa_stats_deferred: stats [devices, 10] per device (no collective; the step reduces them), else [10] over
  the mesh. return_rows (dsa_stats_deferred, kernel attention): also the KD normalizer, the queries with a selected
  key over the mesh (f32 scalar; the sum over the layer's chunks of `meta_rows`, as the attention's own psum)."""
  deferred = stats_deferred(cfg)
  return_rows = return_rows and deferred
  topk = cfg.indexer_topk
  act = _p(mi.batch_axes, mi.ctx_axis)
  dev_spec = _p(mi.all_axes)
  _configure_kernels(cfg)
  replay = _current_replay() if getattr(cfg, "dsa_replay_select", "") else None
  if getattr(cfg, "dsa_replay_select", "") and replay is None:
    raise ValueError("dsa_replay_select: the batch carries no dsa_replay_idx (train.py adds it to every train batch).")

  def body(qi_l, wi_l, ki_l, seg_l, *rep):
    b_l, t, _, _ = qi_l.shape
    rank = _rank(mi)
    qpos = local_token_index(t, mi.cp, rank, mi.load_balanced)
    idxs, valids, metas_l = [], [], []
    rho_sum = jnp.zeros((), jnp.float32)
    rho_cnt = jnp.zeros((), jnp.float32)
    need_max = jnp.zeros((), jnp.int32)
    over_any = jnp.zeros((), jnp.int32)
    cap = 0
    sel_cnt = jnp.zeros((5,), jnp.float32)
    rows_l = jnp.zeros((), jnp.float32)
    for b in range(b_l):
      k_full = ki_l[b, 0] if ki_full else gather_seq(ki_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)  # [S, D]
      seg_full = gather_seq(seg_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)  # [S]
      s = k_full.shape[0]
      idx, valid, cnt = chunked_topk(
          qi_l[b],
          wi_l[b],
          k_full,
          qpos,
          seg_l[b],
          seg_full,
          topk=topk,
          q_chunk=min(cfg.dsa_indexer_q_chunk, t),
          impl=cfg.dsa_indexer_impl,
          tq=cfg.dsa_indexer_q_block,
          tk=cfg.dsa_indexer_k_block,
          synth=(cfg.dsa_synth_a, cfg.dsa_synth_b, cfg.dsa_synth_d0) if getattr(cfg, "dsa_synth_select", False) else None,
          cfg=cfg,
      )
      idx = jax.lax.stop_gradient(idx)
      valid = jax.lax.stop_gradient(valid)
      sel_cnt = sel_cnt + jax.lax.stop_gradient(cnt)
      if rep:
        idx, valid = _replay_selection(rep[0][b], rep[1], idx)
      if cfg.dsa_attention_impl == "tc":
        from maxtext.kernels.dsa import sparse_mla_tc as tc  # pylint: disable=import-outside-toplevel

        metas_l.append(list(tc.build_meta(idx, valid, s, heads, seg=cfg.dsa_seg, qb=cfg.dsa_qb)))
      if cfg.dsa_attention_impl != "kernel" and (cfg.dsa_log_stats or getattr(cfg, "dsa_capacity_replay", False)):
        # statistics only (the other paths take no segment table): union sizes from the XLA reference union
        from maxtext.kernels.dsa import meta as meta_lib  # pylint: disable=import-outside-toplevel

        qb = cfg.dsa_qb
        _, _, usize = meta_lib.union_core(idx, valid, s, qb, cfg.dsa_seg)
        cap = segment_capacity(t, cfg, cap_frac)
        nseg = jnp.maximum((usize + cfg.dsa_seg - 1) // cfg.dsa_seg, 1).reshape(cfg.dsa_num_chunks, -1).sum(axis=1)
        full_blk = jnp.min(qpos.reshape(-1, qb), axis=1) >= topk - 1
        rho_sum += jnp.sum(jnp.where(full_blk, usize.astype(jnp.float32) / topk, 0.0))
        rho_cnt += jnp.sum(full_blk.astype(jnp.float32))
        need_max = jnp.maximum(need_max, jnp.max(nseg).astype(jnp.int32))
        over_any = jnp.maximum(over_any, jnp.any(nseg > cap).astype(jnp.int32))
      if cfg.dsa_attention_impl == "kernel":
        metas, over, need, cap = build_metas(idx, valid, s, heads, t, cfg, cap_frac)
        # the kernels read only the precomputed per-segment arrays: drop the [NB, NC, SEG] union tables (they would
        # be saved for the backward of every layer of the group)
        metas_l.append([dataclasses.replace(m, ukey=m.ukey[:, :1, :], umem=m.umem[:, :1, :, :]) for m in metas])
        if return_rows:  # same chunk order and f32 adds as the attention's rows_all
          nb_c = (t // cfg.dsa_qb) // len(metas)
          rows_l = rows_l + jnp.sum(jnp.stack([meta_rows(m, nb_c, cfg.dsa_qb) for m in metas_l[-1]]))
        # union statistics over blocks whose queries all see >= topk keys (the rho of design 05 / rho survey)
        qb = cfg.dsa_qb
        usize = jnp.concatenate([m.usize for m in metas])
        full_blk = jnp.min(qpos.reshape(-1, qb), axis=1) >= topk - 1
        rho_sum += jnp.sum(jnp.where(full_blk, usize.astype(jnp.float32) / topk, 0.0))
        rho_cnt += jnp.sum(full_blk.astype(jnp.float32))
        need_max = jnp.maximum(need_max, need)
        over_any = jnp.maximum(over_any, jnp.any(over).astype(jnp.int32))
      idxs.append(idx)
      valids.append(valid)
    # [rho numerator, rho count, max segments needed by a chunk, overflow, capacity, selected keys, expected keys,
    # tied rows, rows, top-k check mismatches] over the whole mesh
    red = tuple(mi.all_axes)
    if deferred:
      # this device's values: the step's metrics sum / max them over every (layer, device) row, which is the psum /
      # pmax over the mesh followed by the sum / max over the layers
      stats = jnp.stack(
          [rho_sum, rho_cnt, need_max.astype(jnp.float32), over_any.astype(jnp.float32), jnp.float32(cap), *sel_cnt]
      )[None]
    else:
      stats = jnp.stack(
          [
              jax.lax.psum(rho_sum, red),
              jax.lax.psum(rho_cnt, red),
              jax.lax.pmax(need_max, red).astype(jnp.float32),
              jax.lax.pmax(over_any, red).astype(jnp.float32),
              jnp.float32(cap),
              *[jax.lax.psum(sel_cnt[i], red) for i in range(5)],
          ]
      )
    idx = jnp.stack(idxs)
    valid = jnp.stack(valids)
    # the reference attention needs no metadata: a placeholder keeps the output structure fixed
    metas_out = jax.tree.map(lambda *z: jnp.stack(z)[None], *metas_l) if metas_l else jnp.zeros((1, 1), jnp.int32)
    if return_rows:
      return idx, valid, metas_out, stats, jax.lax.psum(rows_l, red)
    return idx, valid, metas_out, stats

  out_specs = (_p(mi.batch_axes, mi.ctx_axis, None), _p(mi.batch_axes, mi.ctx_axis, None), dev_spec)
  out_specs = out_specs + ((dev_spec,) if deferred else (_p(),)) + ((_p(),) if return_rows else ())
  fn = jax.shard_map(
      body,
      mesh=mi.mesh,
      in_specs=(
          _p(mi.batch_axes, mi.ctx_axis, None, None),
          _p(mi.batch_axes, mi.ctx_axis, None),
          kv_spec(mi, 4) if ki_full else _p(mi.batch_axes, mi.ctx_axis, None),
          act,
      ),
      out_specs=out_specs,
      check_vma=False,
  )
  if replay is not None:
    rep_idx, rep_layer = replay
    fn = jax.shard_map(
        body,
        mesh=mi.mesh,
        in_specs=(
            _p(mi.batch_axes, mi.ctx_axis, None, None),
            _p(mi.batch_axes, mi.ctx_axis, None),
            kv_spec(mi, 4) if ki_full else _p(mi.batch_axes, mi.ctx_axis, None),
            act,
            _p(mi.batch_axes, mi.ctx_axis, None, None),
            _p(),
        ),
        out_specs=out_specs,
        check_vma=False,
    )
    outs = fn(qi, wi, ki, seg, rep_idx, jnp.asarray(rep_layer, jnp.int32) % rep_idx.shape[2])
  else:
    outs = fn(qi, wi, ki, seg)
  idx, valid, metas, stats = outs[:4]
  idx = checkpoint_name(idx, "dsa_topk")
  valid = checkpoint_name(valid, "dsa_topk")
  metas = jax.tree.map(lambda z: checkpoint_name(z, "dsa_topk"), metas)
  if return_rows:
    # saved with the top-k: the rematerialized layer reads it in the backward instead of reducing it again
    rows = checkpoint_name(jax.lax.stop_gradient(outs[4]), "dsa_topk")
    return idx, valid, metas, jax.lax.stop_gradient(stats), rows
  return idx, valid, metas, jax.lax.stop_gradient(stats)


# ------------------------------------------------------------------------------------------------ replayed selection
# dsa_replay_select (performance tests only): an untrained indexer selects unlike a trained one, so the kernel's
# real-selection cost is measured by replaying top-k indices captured from the trained Hy4-preview indexer on long documents. train.py adds
# the replay table to every train batch as dsa_replay_idx [B, S, L, k] int32 (row b of the batch, query position
# in the batch's own sequence layout, L captured layers, -1 = no key; each row ascending with the -1 entries last,
# as the indexer's output) and the decoder names the owning layer's slab (its owning-layer ordinal mod L).
_REPLAY = []
_REPLAY_LAYER = []


@contextlib.contextmanager
def replay_source(table):
  """While active (table not None), owning layers take their top-k from `table` instead of the indexer."""
  _REPLAY.append(table)
  try:
    yield
  finally:
    _REPLAY.pop()


@contextlib.contextmanager
def replay_layer(slot):
  """The owning-layer ordinal (int or traced int32 scalar) whose replayed slab the next owning layer uses."""
  _REPLAY_LAYER.append(slot)
  try:
    yield
  finally:
    _REPLAY_LAYER.pop()


def _current_replay():
  if not _REPLAY or _REPLAY[-1] is None:
    return None
  return _REPLAY[-1], (_REPLAY_LAYER[-1] if _REPLAY_LAYER else 0)


def _replay_selection(rep_l, layer, idx_live):
  """rep_l [t, L, k] (this device's rows), layer: traced slab -> (idx, valid) in the indexer's layout. idx_live (the
  indexer's own selection) stays a dependency so the indexer is still computed and timed."""
  r = jax.lax.dynamic_index_in_dim(rep_l, layer, axis=1, keepdims=False)  # [t, k]
  # never true (selected indices are >= 0); keeps the indexer's top-k (and its scores) alive in the program
  r = jnp.where(jnp.min(idx_live) < -(1 << 30), jnp.int32(-1), r)
  valid = r >= 0
  return jnp.where(valid, r, 0), valid


def replay_permutation(s: int, cp: int, load_balanced: bool):
  """[S] original sequence position of each row of the batch's sequence layout (DUAL_CHUNK_SWAP when the input
  pipeline load-balances the context-parallel layout, else the identity)."""
  if cp <= 1 or not load_balanced:
    return np.arange(s)
  c = s // (2 * cp)
  order = []
  for r in range(cp):
    order += [r, 2 * cp - 1 - r]
  return np.concatenate([np.arange(i * c, (i + 1) * c) for i in order])


def load_replay_table(cfg, data_sharding, cp: int, load_balanced: bool):
  """The global replay table [B, S, L, k] for dsa_replay_select=<dir>: <dir>/d<doc>.l<slab>.npy, each [S, k] int32
  in sequence order (prepared by the replay-capture tooling). Batch row b replays document b mod
  dsa_replay_select_docs; every host reads only its own devices' rows (np.load mmap)."""
  import os  # pylint: disable=import-outside-toplevel

  b = cfg.micro_batch_size_to_train_on
  s = cfg.max_target_length
  nl, nd, k = cfg.dsa_replay_select_layers, cfg.dsa_replay_select_docs, cfg.indexer_topk
  perm = replay_permutation(s, cp, load_balanced)
  files = {}

  def table(d, l):
    if (d, l) not in files:
      a = np.load(os.path.join(cfg.dsa_replay_select, f"d{d}.l{l}.npy"), mmap_mode="r")
      if a.shape != (s, k) or a.dtype != np.int32:
        raise ValueError(f"dsa_replay_select: d{d}.l{l}.npy is {a.shape} {a.dtype}, expected ({s}, {k}) int32")
      files[(d, l)] = a
    return files[(d, l)]

  def cb(index):
    rows_b = range(b)[index[0]]
    pos = perm[index[1]]
    out = np.empty((len(rows_b), pos.size, nl, k), np.int32)
    for i, row in enumerate(rows_b):
      for l in range(nl):
        out[i, :, l, :] = table(row % nd, l)[pos]
    return out

  return jax.make_array_from_callback((b, s, nl, k), data_sharding, cb)


_KD_PROBE = []


@contextlib.contextmanager
def kd_probe(probe):
  """Training only (dsa_kd_teacher_bwd_only): while active, the in-kernel KD of the IndexCache groups computes its
  teacher and KL in the backward only. The forward's KD loss is then 0 (it still carries the gradient), and the KL
  value comes back as the cotangent of `probe` (a scalar the caller differentiates w.r.t.): d probe = sum over the
  layers of their KD losses as they would have been returned (scaled, normalized by their query rows). Without an
  active probe (eval, any caller that does not differentiate) the forward computes the KD loss as before."""
  _KD_PROBE.append(probe)
  try:
    yield
  finally:
    _KD_PROBE.pop()


def _current_kd_probe():
  return _KD_PROBE[-1] if _KD_PROBE else None


def _expert_ag_anchor(cfg):
  """((chunk, group id), ...) for make_sparse_mla_v4's sched_anchor (dsa_expert_ag_anchor / _wo_anchor), or None. Read while tracing
  the layer, so it follows the layer marking of moe.expert_ag_layer / moe_expert_ag_scope."""
  from maxtext.layers import moe as moe_lib  # pylint: disable=import-outside-toplevel

  anchors = []
  for which, key in (("wi", "dsa_expert_ag_anchor"), ("wo", "dsa_expert_ag_wo_anchor")):
    chunk = int(getattr(cfg, key, -1))
    meta = dict(moe_lib.expert_ag_metadata(cfg, which))
    if chunk >= 0 and "_scheduling_group_id" in meta:
      anchors.append((chunk, int(meta["_scheduling_group_id"])))
  return tuple(anchors) or None


def _group_student(cfg, qi_b, wi_b, ki_b, m_b):
  """The IndexCache group's student of one batch row: (logq [n_chunks, cap, QB, SEG], rows [n_chunks])."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  qb = cfg.dsa_qb
  f32 = bool(getattr(cfg, "dsa_indexer_fp32_scores", False))
  t_, j_, d_ = qi_b.shape
  nb = t_ // qb
  nb_c = nb // len(m_b)
  qi_blk = qi_b.reshape(nb, qb * j_, d_)
  wi_blk = wi_b.reshape(nb, qb, j_)
  s_keys = ki_b.shape[0]
  if getattr(cfg, "dsa_kd_student_saved_logq", False):
    # one custom_vjp for the layer's chunks: the backward starts from the saved logq, the chunks' key gathers are
    # chained and the key gradient accumulated in one buffer (SparseCore deterministic scatter-add if asked)
    return make_student_logq_layer(
        m_b,
        s_keys,
        scatter="sc" if getattr(cfg, "dsa_kd_student_sc_scatter", False) else "xla",
        f32=f32,
        inflight=KD_STUDENT_INFLIGHT,
    )(qi_blk, wi_blk, ki_b)

  # once per chunk, its scores / softmax recomputed in the backward
  @jax.checkpoint
  def chunk_logq(qb_, wb_, k_, m_):
    return student_logq_chunk(m_, qb_, wb_, k_, student=S4.make_kd_student(m_, s_keys, f32=f32))

  lqs = [
      chunk_logq(qi_blk[i * nb_c : (i + 1) * nb_c], wi_blk[i * nb_c : (i + 1) * nb_c], ki_b, m_b[i])
      for i in range(len(m_b))
  ]
  return jnp.stack([x[0] for x in lqs]), jnp.stack([x[1] for x in lqs])


def group_logq(mi: MeshInfo, cfg, qi, wi, ki, metas):
  """dsa_kd_logq_recompute: the IndexCache group head's student log-probabilities, recomputed (the backward of
  the decoder's shared layers) from the head's indexer outputs qi [B, T, J, D], wi [B, T, J] and its local
  indexer key ki [B, T, D] (gathered here as `gather_kv` does in the head) over the group's segment tables. Same
  values and layout as the head's `attention(..., kd_return_logq=True)` logq: [devices, B_local, n_chunks, cap, QB,
  SEG]. No gradient (the caller routes the shared layers' logq gradient to the head's own student)."""
  _configure_kernels(cfg)
  sg = jax.lax.stop_gradient
  (ki_g,) = gather_kv(mi, sg(ki))
  dev_spec = _p(mi.all_axes)

  def body(qi_l, wi_l, ki_l, metas_l):
    lqs = []
    for b in range(qi_l.shape[0]):
      m_b = jax.tree.map(lambda z: z[0, b], metas_l)  # pylint: disable=cell-var-from-loop
      lqs.append(_group_student(cfg, qi_l[b], wi_l[b], ki_l[b, 0], m_b)[0])
    return jnp.stack(lqs)[None]

  act3 = _p(mi.batch_axes, mi.ctx_axis, None)
  act4 = _p(mi.batch_axes, mi.ctx_axis, None, None)
  fn = jax.shard_map(
      body, mesh=mi.mesh, in_specs=(act4, act3, kv_spec(mi, 4), dev_spec), out_specs=dev_spec, check_vma=False
  )
  return sg(fn(sg(qi), sg(wi), ki_g, metas))


def attention(
    mi: MeshInfo,
    cfg,
    q_abs,
    c,
    k_pe,
    sink,
    idx,
    valid,
    metas,
    kv_full=False,
    kd_teacher=False,
    kd=None,
    kd_return_logq=False,
    kd_logq=None,
    kd_rows_g=None,
):
  """q_abs [B, T, H, 576], c [B, T, 512], k_pe [B, T, 64] (global, sharded like the activations; with kv_full c and
  k_pe are already gathered by `gather_kv`), sink [H] ->
  (o [B, T, H, 512], lse [B, T, H] with the sink, max logit [B, T, H] over the selected keys without the sink), plus
  with kd_teacher (kernel only) the sparse KD teacher in segment layout [devices, B_local, n_chunks, cap, QB, SEG]
  (sparse_mla_sc.kd_teachers; no gradient). With kd = (qi, wi, ki_g) (kernel only) the sparse-stage indexer loss is
  computed chunk by chunk right after each chunk's teacher (one chunk's teacher alive at a time) and returned
  instead: (o, lse, max logit, scaled KD loss). kd_return_logq (with kd): the student's log-probabilities are computed
  once per chunk and also returned, (logq [devices, B_local, n_chunks, cap, QB, SEG], rows [devices, B_local,
  n_chunks]), for the IndexCache group's shared layers. kd_logq (a shared layer, without kd): that cached student;
  only this layer's teacher is computed and the KL against it returned (the gradient goes to logq, so the group's
  student runs its backward once).
  q_abs may be the pair (q_lat [B, T, H, 512], q_pe [B, T, H, 64]) (dsa_q_split): the kernels read the two pieces and
  return their gradients as the pair (no [.., 576] concatenate / dQ split in XLA); impl 'tc' / 'xla' join them.
  kd_rows_g (dsa_stats_deferred): the group's KD normalizer from `indexer_and_meta(return_rows=True)` (replicated f32
  scalar), used by the backward-only KD instead of its own psum of the student's rows (same value).
  kd_logq = (logq, None) (dsa_kd_rows_from_meta): the cached student's per-chunk rows are counted here from this
  layer's own segment tables (meta_rows, same value) instead of being carried from the group head."""
  split = isinstance(q_abs, (tuple, list))
  if split:
    q_abs = tuple(q_abs)
  # dsa_kd_rows_from_meta: the shared layer takes only the cached logq; its rows come from its own tables (body)
  rows_from_meta = kd_logq is not None and kd_logq[1] is None
  if rows_from_meta:
    kd_logq = (kd_logq[0],)
  heads = (q_abs[0] if split else q_abs).shape[2]
  dev_spec = _p(mi.all_axes)
  impl = cfg.dsa_attention_impl
  _configure_kernels(cfg)
  if (kd_teacher or kd is not None or kd_logq is not None) and impl != "kernel":
    raise ValueError("the in-kernel KD teacher needs dsa_attention_impl='kernel'")
  red = tuple(mi.all_axes)
  qb = cfg.dsa_qb
  f32 = bool(getattr(cfg, "dsa_indexer_fp32_scores", False))
  probe = _current_kd_probe() if getattr(cfg, "dsa_kd_teacher_bwd_only", False) else None
  # every KD of this call through the in-kernel shared-student path (fused_s below): the only one with a backward-only
  # teacher; any other KD path keeps its forward teacher
  bwd_only = (
      probe is not None
      and impl == "kernel"
      and getattr(cfg, "dsa_kd_fused", False)
      and (
          kd_logq is not None
          or (kd is not None and kd_return_logq and getattr(cfg, "dsa_kd_student_fused_teacher", False))
      )
  )

  # dsa_kd_logq_recompute: the backward-only group head counts its KD rows from its segment tables (see body)
  head_rows_meta = bwd_only and kd is not None and bool(getattr(cfg, "dsa_kd_logq_recompute", False))

  def group_student(qi_b, wi_b, ki_b, m_b):
    return _group_student(cfg, qi_b, wi_b, ki_b, m_b)

  def body(q_l, c_l, kpe_l, sink_, idx_l, valid_l, metas_l, *kd_l):
    b_l = (q_l[0] if split else q_l).shape[0]
    t_l = (q_l[0] if split else q_l).shape[1]

    def cached_student(b, m_b):
      """A shared layer's cached student of batch row b: (logq [n_chunks, cap, QB, SEG], rows [n_chunks])."""
      if rows_from_meta:  # rows from this layer's segment tables (the student's count: queries with a selected slot)
        nb_c = t_l // qb // len(m_b)
        return kd_l[0][0, b], jnp.stack([meta_rows(m, nb_c, qb) for m in m_b])
      return kd_l[0][0, b], kd_l[1][0, b]

    os_, ls_, ms_, ts_, lq_, rq_ = [], [], [], [], [], []
    kd_tot = jnp.zeros((), jnp.float32)
    kd_rows = jnp.zeros((), jnp.float32)
    pre_students, probe_in = {}, None
    if bwd_only:
      # the rows (queries with a selected key) normalize the KD loss and so weight the probe: known before the kernel
      # (the group head computes its student first), so the probe's cotangent is the loss as returned
      if kd_rows_g is not None:
        rows_in, kd_l = kd_l[-1], kd_l[:-1]
      probe_l, kd_l = kd_l[-1], kd_l[:-1]
      rows_all = jnp.zeros((), jnp.float32)
      for b in range(b_l):
        m_b = jax.tree.map(lambda z: z[0, b], metas_l)  # pylint: disable=cell-var-from-loop
        if kd_logq is not None:
          pre_students[b] = cached_student(b, m_b)
        elif head_rows_meta:
          # dsa_kd_logq_recompute: the head's rows from its segment tables (meta_rows, same value), so nothing in the
          # forward reads the student: its forward is dropped and runs in the group's backward instead
          nb_c = t_l // qb // len(m_b)
          lq_h = group_student(kd_l[0][b], kd_l[1][b], kd_l[2][b, 0], m_b)[0]
          pre_students[b] = (lq_h, jnp.stack([meta_rows(m, nb_c, qb) for m in m_b]))
        else:
          pre_students[b] = group_student(kd_l[0][b], kd_l[1][b], kd_l[2][b, 0], m_b)
        rows_all = rows_all + jnp.sum(jax.lax.stop_gradient(pre_students[b][1]))
      rows_g = rows_in if kd_rows_g is not None else jax.lax.psum(rows_all, red)
      probe_in = probe_l * jax.lax.stop_gradient(cfg.indexer_loss_scaling_factor / jnp.maximum(rows_g, 1.0))
    for b in range(b_l):
      q_b = tuple(z[b] for z in q_l) if split else q_l[b]  # pylint: disable=not-an-iterable
      c_full = c_l[b, 0] if kv_full else gather_seq(c_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      kpe_full = kpe_l[b, 0] if kv_full else gather_seq(kpe_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      if impl == "kernel":
        from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

        m_b = jax.tree.map(lambda z: z[0, b], metas_l)  # pylint: disable=cell-var-from-loop
        fused = kd is not None and getattr(cfg, "dsa_kd_fused", False) and not kd_return_logq
        # a shared layer with the group's cached student: its teacher and KL inside the kernel too (forward on the
        # forward's staged rows, the KL gradient in the backward on the re-gathered rows)
        fused_s = kd_logq is not None and getattr(cfg, "dsa_kd_fused", False)
        # the group head with a cached student (kd_return_logq): the student first, then its own teacher and KL inside
        # the kernel exactly as a shared layer (fused_s); the KL gradient reaches the student through logq
        fused_f = kd is not None and kd_return_logq and getattr(cfg, "dsa_kd_student_fused_teacher", False)
        if fused_f:
          lq_b, rows_b = pre_students[b] if bwd_only else group_student(kd_l[0][b], kd_l[1][b], kd_l[2][b, 0], m_b)
          lq_.append(lq_b)
          rq_.append(rows_b)
          fused_s = True
        elif fused_s:
          lq_b, rows_b = cached_student(b, m_b)
        if fused_s:

          def kd_chunk_s(t_i, m_, lq_c, r_c):
            return kl_from_logq(t_i, m_, lq_c[0]), jax.lax.stop_gradient(r_c[0])

          fn_s = S4.make_sparse_mla_v4(
              heads,
              keep_staging=False,
              scatter_groups=cfg.dsa_num_chunks,
              reverse_bwd=True,
              residual_name="dsa_residuals",
              return_lse=True,
              zero_dropped=getattr(cfg, "dsa_zero_dropped", False),
              lane_stats=getattr(cfg, "dsa_lane_stats", True),
              kd_chunk=kd_chunk_s,
              kd_shared=(False, False),
              kd_bwd_only=bwd_only,
              kd_kl_kernel=bool(getattr(cfg, "dsa_kd_kl_in_kernel", False)) and S4.TEACHER_IN_BWD,
              sched_anchor=_expert_ag_anchor(cfg),
          )
          if bwd_only:
            o, lse, mx, lns, kl = fn_s(q_b, c_full, kpe_full, sink_.astype(jnp.float32), m_b, probe_in, lq_b, rows_b)
            r = jnp.sum(jax.lax.stop_gradient(rows_b))
          else:
            o, lse, mx, lns, kl, r = fn_s(q_b, c_full, kpe_full, sink_.astype(jnp.float32), m_b, lq_b, rows_b)
          kd_tot += kl
          kd_rows += r
        elif fused:
          # KD inside the kernel's forward / backward on the attention's own staged rows (sparse_mla_sc kd_chunk)
          qi_b, wi_b, ki_b = kd_l[0][b], kd_l[1][b], kd_l[2][b, 0]
          t_, j_, d_ = qi_b.shape
          s_keys = ki_b.shape[0]

          def kd_chunk(t_i, m_, qb_, wb_, k_, s_keys=s_keys):
            # the student's key gather waits for this chunk's teacher (itself after the chunk's latent gather)
            st = S4.make_kd_student(m_, s_keys, f32=f32)  # pylint: disable=cell-var-from-loop
            return kd_loss_staged_chunk(t_i, m_, qb_, wb_, k_, student=lambda a, b, k: st(a, b, k, t_i))

          fn_k = S4.make_sparse_mla_v4(
              heads,
              keep_staging=False,
              scatter_groups=scatter_groups(cfg),
              reverse_bwd=True,
              residual_name="dsa_residuals",
              return_lse=True,
              zero_dropped=getattr(cfg, "dsa_zero_dropped", False),
              lane_stats=getattr(cfg, "dsa_lane_stats", True),
              kd_chunk=kd_chunk,
          )
          o, lse, mx, lns, kl, r = fn_k(
              q_b,
              c_full,
              kpe_full,
              sink_.astype(jnp.float32),
              m_b,
              qi_b.reshape(t_ // qb, qb * j_, d_),
              wi_b.reshape(t_ // qb, qb, j_),
              ki_b,
          )
          kd_tot += kl
          kd_rows += r
        else:
          o, lse, mx, lns = _kernel_fn(
              heads, scatter_groups(cfg), getattr(cfg, "dsa_zero_dropped", False), getattr(cfg, "dsa_lane_stats", True)
          )(q_b, c_full, kpe_full, sink_.astype(jnp.float32), m_b)
        sg = jax.lax.stop_gradient
        if kd_teacher:
          ts_.append(S4.kd_teachers(sg(q_b), sg(c_full), sg(kpe_full), sg(lns), m_b, heads=heads))
        if kd_logq is not None and not fused_s:  # a shared layer: its own teacher against the group's cached student
          lq_b, rows_b = cached_student(b, m_b)

          def consume_s(i, teacher, m_b=m_b, lq_b=lq_b, rows_b=rows_b):
            return kl_from_logq(teacher, m_b[i], lq_b[i]), rows_b[i]

          for kl, r in S4.kd_teachers(sg(q_b), sg(c_full), sg(kpe_full), sg(lns), m_b, heads=heads, consume=consume_s):
            kd_tot += kl
            kd_rows += r
        if kd is not None and not fused and kd_return_logq and not fused_f:
          lq_b, rows_b = group_student(kd_l[0][b], kd_l[1][b], kd_l[2][b, 0], m_b)

          def consume_f(i, teacher, m_b=m_b, lq_b=lq_b, rows_b=rows_b):
            return kl_from_logq(teacher, m_b[i], lq_b[i]), rows_b[i]

          for kl, r in S4.kd_teachers(sg(q_b), sg(c_full), sg(kpe_full), sg(lns), m_b, heads=heads, consume=consume_f):
            kd_tot += kl
            kd_rows += r
          lq_.append(lq_b)
          rq_.append(rows_b)
        elif kd is not None and not fused and not kd_return_logq:
          qi_b, wi_b, ki_b = kd_l[0][b], kd_l[1][b], kd_l[2][b, 0]
          t_, j_, d_ = qi_b.shape
          nb = t_ // qb
          nb_c = nb // len(m_b)
          qi_blk = qi_b.reshape(nb, qb * j_, d_)
          wi_blk = wi_b.reshape(nb, qb, j_)
          s_keys = ki_b.shape[0]

          # per chunk: the student / KL intermediates are recomputed in the backward (jax.checkpoint)
          @jax.checkpoint
          def chunk_kd(t_i, qb_, wb_, k_, m_):
            return kd_loss_staged_chunk(t_i, m_, qb_, wb_, k_, student=S4.make_kd_student(m_, s_keys, f32=f32))  # pylint: disable=cell-var-from-loop

          def consume(i, teacher, m_b=m_b, qi_blk=qi_blk, wi_blk=wi_blk, ki_b=ki_b, nb_c=nb_c):
            return chunk_kd(teacher, qi_blk[i * nb_c : (i + 1) * nb_c], wi_blk[i * nb_c : (i + 1) * nb_c], ki_b, m_b[i])  # pylint: disable=cell-var-from-loop

          for kl, r in S4.kd_teachers(sg(q_b), sg(c_full), sg(kpe_full), sg(lns), m_b, heads=heads, consume=consume):
            kd_tot += kl
            kd_rows += r
      elif impl == "tc":
        m_f, m_b = jax.tree.map(lambda z: z[0, b], metas_l)  # pylint: disable=cell-var-from-loop
        q_cat = jnp.concatenate(q_b, axis=-1) if split else q_b
        o, lse = _tc_kernel_fn(heads)(q_cat, c_full, kpe_full, sink_.astype(jnp.float32), m_f, m_b)
        mx = lse  # the v2 kernel has no max output (QK-Clip is rejected with impl='tc' by the config check)
      else:
        q_cat = jnp.concatenate(q_b, axis=-1) if split else q_b
        o, lse, mx = sparse_attention_ref_chunked(
            q_cat, c_full, kpe_full, sink_.astype(jnp.float32), idx_l[b], valid_l[b]
        )
      os_.append(o)
      ls_.append(lse)
      ms_.append(jax.lax.stop_gradient(mx))
    out = (jnp.stack(os_), jnp.stack(ls_), jnp.stack(ms_))
    if kd_teacher:
      out = out + (jnp.stack(ts_)[None],)
    if bwd_only:
      # the KD output is 0 here (its value comes back through the probe), only its gradient matters: scale / rows on
      # every device. psum(kd) / rows gives that through the psum's transpose (one more scalar collective per layer in
      # the backward); kd * n_devices / rows gives the same gradient with no collective (the replicated output's
      # cotangent reaches each device divided by the device count)
      n_dev = math.prod(mi.mesh.shape[a] for a in red)
      out = out + ((kd_tot * (n_dev / jnp.maximum(rows_g, 1.0)))[None],)
    elif kd is not None or kd_logq is not None:
      rows = jax.lax.psum(jax.lax.stop_gradient(kd_rows), red)
      out = out + ((jax.lax.psum(kd_tot, red) / jnp.maximum(rows, 1.0))[None],)
    if kd_return_logq:
      out = out + (jnp.stack(lq_)[None], jax.lax.stop_gradient(jnp.stack(rq_))[None])
    return out

  act3 = _p(mi.batch_axes, mi.ctx_axis, None)
  act4 = _p(mi.batch_axes, mi.ctx_axis, None, None)
  kv3 = kv_spec(mi, 4) if kv_full else act3
  has_kd = kd is not None or kd_logq is not None
  out_specs = (act4, act3, act3) + ((dev_spec,) if kd_teacher else ()) + ((_p(None),) if has_kd else ())
  out_specs = out_specs + ((dev_spec, dev_spec) if kd_return_logq else ())
  in_specs = ((act4, act4) if split else act4, kv3, kv3, _p(None), act3, act3, dev_spec)
  if kd is not None:
    in_specs = in_specs + (act4, act3, kv_spec(mi, 4))
  elif kd_logq is not None:
    in_specs = in_specs + ((dev_spec,) if rows_from_meta else (dev_spec, dev_spec))
  extra = kd if kd is not None else (tuple(kd_logq) if kd_logq is not None else ())
  if bwd_only:  # replicated: its cotangent is summed over the devices by the shard_map transpose
    in_specs = in_specs + (_p(),)
    extra = tuple(extra) + (jnp.asarray(probe, jnp.float32),)
    if kd_rows_g is not None:
      in_specs = in_specs + (_p(),)
      extra = extra + (jnp.asarray(kd_rows_g, jnp.float32),)
  fn = jax.shard_map(body, mesh=mi.mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
  if getattr(cfg, "dsa_q_rowmajor", False):
    # the kernels read q as row-major [T / QB, QB * H, 576] blocks: ask the producer (the absorbed-q einsum) for that
    # layout instead of XLA's preferred dot output layout followed by a relayout copy of the whole q
    from jax.experimental.layout import Layout, with_layout_constraint  # pylint: disable=import-outside-toplevel

    q_abs = jax.tree.map(lambda z: with_layout_constraint(z, Layout(major_to_minor=tuple(range(z.ndim)))), q_abs)
  outs = fn(q_abs, c, k_pe, sink, idx, valid, metas, *extra)
  if has_kd:
    n_extra = 2 if kd_return_logq else 0
    kd_i = len(outs) - 1 - n_extra
    outs = outs[:kd_i] + (outs[kd_i][0] * cfg.indexer_loss_scaling_factor,) + outs[kd_i + 1 :]
  return outs


def _chunk_valid(meta, qb):
  """[cap, QB, SEG] slot membership of a chunk's segment table, and the live-segment mask [cap]."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  cap = meta.num_seg_cap
  live = jnp.arange(cap) < meta.num_seg
  bits = S4.segment_mem(meta)[:, 0, :]  # [cap, SEG]
  member = (jnp.right_shift(bits[:, None, :], jnp.arange(qb, dtype=bits.dtype)[None, :, None]) & 1) == 1
  return member & live[:, None, None], live


def student_logq_chunk(meta, qi_blocks, wi_blocks, ki_full, *, group: int = 16, student=None):
  """Student log-probabilities of one query chunk in segment layout: logq [cap, QB, SEG] (log softmax of each
  query's scores over its selected keys; garbage outside the valid slots), plus the number of queries with a selected
  key. qi_blocks [NB_c, QB * J, D], wi_blocks [NB_c, QB, J], ki_full [S, D]; the gradient reaches all three."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  cap, seg = meta.num_seg_cap, meta.seg
  nb_c = qi_blocks.shape[0]
  qb = wi_blocks.shape[1]
  s_keys = ki_full.shape[0]
  grp = meta.seg_group
  rows = S4.staged_indices(meta, s_keys).reshape(cap, seg)
  ki32 = ki_full.astype(jnp.float32)

  def scores(xs):
    g_, r_ = xs  # [group], [group, SEG]
    qs = jnp.take(qi_blocks, g_, axis=0).astype(jnp.float32)  # [group, QB * J, D]
    ws = jnp.take(wi_blocks, g_, axis=0).astype(jnp.float32)  # [group, QB, J]
    ks = jnp.take(ki32, r_, axis=0)  # [group, SEG, D]
    a = jax.nn.relu(jnp.einsum("gmd,gkd->gmk", qs, ks))
    return jnp.einsum("gqjk,gqj->gqk", a.reshape(a.shape[0], qb, -1, seg), ws)

  if student is not None:  # the Pallas student (sparse_mla_sc.make_kd_student): staged keys, scores in VMEM
    score = student(qi_blocks, wi_blocks, ki_full)
  else:
    score = jax.lax.map(jax.checkpoint(scores), (grp.reshape(-1, group), rows.reshape(-1, group, seg)))
    score = score.reshape(cap, qb, seg)
  return _logq_from_scores(meta, score, nb_c)


def _logq_from_scores(meta, score, nb_c):
  """(logq [cap, QB, SEG], queries with a selected key) of a chunk's student scores in segment layout: each query's
  log softmax over its selected slots, which span the block's consecutive segments."""
  qb = score.shape[1]
  valid, live = _chunk_valid(meta, qb)
  grp = meta.seg_group
  gid = jnp.where(live, grp, nb_c)  # dead segments go to an extra block
  neg = jnp.float32(-1e30)
  smax = jnp.max(jnp.where(valid, score, neg), axis=-1)  # [cap, QB]
  bmax = jax.ops.segment_max(smax, gid, num_segments=nb_c + 1)  # [NB_c + 1, QB]
  bmax = jax.lax.stop_gradient(jnp.maximum(bmax, neg))
  # exp of the masked argument (not a masked exp): exp overflowing in an unselected slot would make the gradient NaN
  e = jnp.exp(jnp.where(valid, score - bmax[gid][:, :, None], -jnp.inf))
  bsum = jax.ops.segment_sum(jnp.sum(e, axis=-1), gid, num_segments=nb_c + 1)  # [NB_c + 1, QB]
  has = bsum > 0
  lse = bmax + jnp.log(jnp.where(has, bsum, 1.0))
  logq = score - lse[gid][:, :, None]
  return logq, jnp.sum(has[:nb_c].astype(jnp.float32))


def _logq_from_stats(meta, score, bmax, bsum):
  """_logq_from_scores from the kernel's per-block running max / sum (kd_student_fwd_stats): bmax, bsum [NB_c, QB, 1].
  Slots outside the selection (and dead segments, whose scores are unwritten) read 0."""
  qb = score.shape[1]
  valid, _ = _chunk_valid(meta, qb)
  has = bsum[:, :, 0] > 0
  lse = bmax[:, :, 0] + jnp.log(jnp.where(has, bsum[:, :, 0], 1.0))  # [NB_c, QB]
  nb_c = bmax.shape[0]
  gid = jnp.minimum(meta.seg_group, nb_c - 1)
  logq = jnp.where(valid, score - lse[gid][:, :, None], 0.0)
  return logq, jnp.sum(has.astype(jnp.float32))


def _logq_grad(meta, logq, g, nb_c):
  """d score of logq = log_softmax(score) over each query's selected slots (one block's segments), from the saved
  logq: ds = g - Q * sum(g), Q = exp(logq), on the valid slots (0 elsewhere; logq there is garbage and never read
  unmasked). Same value as differentiating _logq_from_scores (Q there is e / sum e: last-ulp differences)."""
  qb = logq.shape[1]
  valid, live = _chunk_valid(meta, qb)
  gid = jnp.where(live, meta.seg_group, nb_c)
  gv = jnp.where(valid, g, 0.0)
  gsum = jax.ops.segment_sum(jnp.sum(gv, axis=-1), gid, num_segments=nb_c + 1)  # [NB_c + 1, QB]
  q = jnp.exp(jnp.where(valid, logq, -jnp.inf))
  return jnp.where(valid, gv - q * gsum[gid][:, :, None], 0.0)


def _logq_grad_sums(meta, g, nb_c):
  """[cap, QB, 1] each query's sum of g over its selected slots in all of its block's segments, per segment (the
  gsum of _logq_grad, for kd_student_bwd_from_logq)."""
  qb = g.shape[1]
  valid, live = _chunk_valid(meta, qb)
  gid = jnp.where(live, meta.seg_group, nb_c)
  gsum = jax.ops.segment_sum(jnp.sum(jnp.where(valid, g, 0.0), axis=-1), gid, num_segments=nb_c + 1)
  return gsum[gid][:, :, None]


def make_student_logq(meta, num_keys: int, nb_c: int, *, gather=None, scatter=None, interpret=False, f32=False):
  """f(qi_blocks, wi_blocks, ki_full) -> (logq [cap, QB, SEG], queries with a selected key) of one chunk with the
  Pallas student (sparse_mla_sc.kd_student_parts), differentiable in qi / wi / ki. Same value as
  student_logq_chunk(..., student=make_kd_student(...)); the backward starts from the saved logq (an output that
  the IndexCache group keeps anyway for its shared layers) instead of re-running the student's forward under
  jax.checkpoint: one key-row gather and one score kernel less per chunk."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  fwd, bwd = S4.kd_student_parts(num_keys, gather=gather, scatter=scatter, interpret=interpret, f32=f32)

  @jax.custom_vjp
  def f(qi_blocks, wi_blocks, ki_full, m):
    return _logq_from_scores(m, fwd(qi_blocks, wi_blocks, ki_full, m), nb_c)

  def f_fwd(qi_blocks, wi_blocks, ki_full, m):
    logq, rows = _logq_from_scores(m, fwd(qi_blocks, wi_blocks, ki_full, m), nb_c)
    # not named for the remat policy: the layer's logq output is kept for the shared layers anyway, and a named
    # residual would be a second whole-group copy (see make_student_logq_layer)
    return (logq, rows), (qi_blocks, wi_blocks, ki_full, m, logq)

  def f_bwd(res, g):
    qi_blocks, wi_blocks, ki_full, m, logq = res
    ds = _logq_grad(m, logq, g[0], nb_c)
    return bwd(qi_blocks, wi_blocks, ki_full, m, None, ds) + (None,)

  f.defvjp(f_fwd, f_bwd)
  return lambda qi_blocks, wi_blocks, ki_full: f(qi_blocks, wi_blocks, ki_full, meta)


def make_student_logq_layer(
    metas, num_keys: int, *, gather=None, scatter="xla", inflight: int = 0, interpret=False, f32=False
):
  """The IndexCache group's student over every query chunk of a layer in one custom_vjp: f(qi_blk [NB, QB * J, D],
  wi_blk [NB, QB, J], ki [S, D]) -> (logq [n_chunks, cap, QB, SEG], rows [n_chunks]). Same values as
  make_student_logq per chunk. One custom_vjp for the layer lets the chunks be chained: with inflight > 0 chunk i's
  key-row gather waits for chunk i - inflight's kernel (forward and backward), so at most `inflight` chunks' staged
  key rows and staged dk (cap * SEG rows each) are alive (0: no chain); the key gradient is accumulated in one
  [S, D] f32 buffer across the chunks: scatter='sc' by the SparseCore deterministic scatter-add continuing from the
  previous chunk's sum (one subcore per key, block order; bitwise reproducible), 'xla' by an in-place XLA
  scatter-add."""
  from maxtext.kernels.dsa import sparse_mla_sc as S4  # pylint: disable=import-outside-toplevel

  if scatter not in ("xla", "sc"):
    raise ValueError(f"make_student_logq_layer: scatter must be 'xla' or 'sc', got {scatter!r}")
  n_ch = len(metas)
  gather = gather or (lambda x, r, n: S4.sc_gather(x, r, n))  # pylint: disable=unnecessary-lambda

  def stage(ki_u32, m, dep):
    rows = S4.staged_indices(m, num_keys)
    if dep is not None:
      rows = S4._after(rows, dep)  # pylint: disable=protected-access
    return gather(ki_u32, rows, m.num_seg * m.seg)

  def dep_of(hist, i):
    return hist[i - inflight] if inflight and i >= inflight else None

  def fwd_all(qi_blk, wi_blk, ki, ms):
    nb_c = qi_blk.shape[0] // n_ch
    ki_u32 = S4.pack_key128(ki)
    w32 = wi_blk.astype(jnp.float32)
    lqs, rows, hist = [], [], []
    for i, m in enumerate(ms):
      sl = slice(i * nb_c, (i + 1) * nb_c)
      kst = stage(ki_u32, m, dep_of(hist, i))
      if KD_STUDENT_FWD_STATS:
        score, smax, ssum = S4.kd_student_fwd_stats(qi_blk[sl], w32[sl], kst, m, interpret=interpret, f32=f32)
        lq, r = _logq_from_stats(m, score, smax, ssum)
      else:
        score = S4.kd_student_fwd(qi_blk[sl], w32[sl], kst, m, interpret=interpret, f32=f32)
        lq, r = _logq_from_scores(m, score, nb_c)
      lqs.append(lq)
      rows.append(r)
      hist.append(jax.lax.stop_gradient(lq))
    return jnp.stack(lqs), jnp.stack(rows)

  @jax.custom_vjp
  def f(qi_blk, wi_blk, ki, ms):
    return fwd_all(qi_blk, wi_blk, ki, ms)

  def f_fwd(qi_blk, wi_blk, ki, ms):
    logq, rows = fwd_all(qi_blk, wi_blk, ki, ms)
    # Deliberately not checkpoint_name'd: the layer's logq output is already kept across the decoder (the shared
    # layers read it, forward and backward), and a residual named for the remat policy is saved separately from it:
    # a second [layers, chunks, cap, QB, SEG] f32 copy (+5.6 GiB at 256K with 16-way context parallelism, over HBM). Unnamed, a rematerialized
    # layer re-runs this forward in its backward (one score kernel per chunk); without remat it is kept as is.
    return (logq, rows), (qi_blk, wi_blk, ki, ms, logq)

  def f_bwd(res, g):
    qi_blk, wi_blk, ki, ms, logq = res
    g_lq = g[0]
    nb_c = qi_blk.shape[0] // n_ch
    ki_u32 = S4.pack_key128(ki)
    w32 = wi_blk.astype(jnp.float32)
    dqis, dws = [None] * n_ch, [None] * n_ch
    dk_acc = dk_tok = None
    hist = []
    for n, i in enumerate(reversed(range(n_ch))):  # the order the forward's consumers hand back their gradients
      m = ms[i]
      sl = slice(i * nb_c, (i + 1) * nb_c)
      kst = stage(ki_u32, m, dep_of(hist, n))
      if KD_STUDENT_DS_IN_KERNEL:
        gsum = _logq_grad_sums(m, g_lq[i], nb_c)
        dqi, dw, dk = S4.kd_student_bwd_from_logq(
            qi_blk[sl], w32[sl], kst, g_lq[i], logq[i], gsum, m, interpret=interpret, f32=f32
        )
      else:
        ds = _logq_grad(m, logq[i], g_lq[i], nb_c)
        dqi, dw, dk = S4.kd_student_bwd(qi_blk[sl], w32[sl], kst, ds, m, interpret=interpret, f32=f32)
      if scatter == "sc":
        keys = S4.scatter_rows(m, num_keys)
        if S4.DET_SCATTER and S4.INPLACE_SCATTER and m.x_ranges_fine is not None:
          # in place, untouched key sub-tiles skipped (same addition order as below), as the attention's dKV
          if dk_acc is None:
            nc_ = S4._num_sc_cores()  # pylint: disable=protected-access
            dk_acc = jnp.zeros((-(-num_keys // (2048 * nc_)) * 2048 * nc_, dk.shape[1]), jnp.float32)
          dk_acc = S4.sc_scatter_add_det_inplace(
              [dk], [keys], [m.x_ranges_fine], dk_acc, deps=() if dk_tok is None else (dk_tok,)
          )
          dk_tok = dk_acc[:1, :1]
        elif S4.DET_SCATTER and m.x_ranges_fine is not None:
          dk_acc = S4.sc_scatter_add_det([dk], [keys], [m.x_ranges_fine], num_keys, init=dk_acc)
        else:
          dk_acc = S4.sc_scatter_add_multi(
              [dk], [keys], num_keys, seg=m.seg, ranges=[S4.block_ranges(m, num_keys)], init=dk_acc
          )
      else:
        live = jnp.repeat(jnp.arange(m.num_seg_cap) < m.num_seg, m.seg)
        if dk_acc is None:
          dk_acc = jnp.zeros((num_keys, dk.shape[1]), jnp.float32)
        dk_acc = dk_acc.at[S4.staged_indices(m, num_keys)].add(jnp.where(live[:, None], dk, 0.0))
      dqis[i], dws[i] = dqi, dw
      hist.append(jax.lax.stop_gradient(dw))
    dqi_all = jnp.concatenate(dqis, axis=0).astype(qi_blk.dtype)
    dw_all = jnp.concatenate(dws, axis=0).astype(wi_blk.dtype)
    return dqi_all, dw_all, dk_acc[:num_keys].astype(ki.dtype), None

  f.defvjp(f_fwd, f_bwd)
  return lambda qi_blk, wi_blk, ki: f(qi_blk, wi_blk, ki, list(metas))


def kl_from_logq(teacher, meta, logq):
  """Sum over a chunk's valid slots of the KL terms of `teacher` [cap, QB, SEG] against the student log-probabilities
  `logq` of the same chunk (student_logq_chunk); the gradient reaches logq only."""
  valid, _ = _chunk_valid(meta, teacher.shape[1])
  t = jax.lax.stop_gradient(jnp.where(valid, teacher, 0.0))
  # logq is not defined outside the valid slots: select it away before the KL terms, so their backward sees only
  # the zero cotangent of the outer select there
  logq = jnp.where(valid, logq, 0.0)
  return jnp.sum(jnp.where(valid, _kl_terms(t, logq), 0.0))


def kd_loss_staged_chunk(teacher, meta, qi_blocks, wi_blocks, ki_full, *, group: int = 16, student=None):
  """Sparse KD of one query chunk in segment layout. teacher [cap, QB, SEG] (kd_teacher_staged), qi_blocks
  [NB_c, QB * J, D], wi_blocks [NB_c, QB, J] (this chunk's query blocks), ki_full [S, D] (every key, sequence order).
  Student: softmax over each query's selected keys of sum_j w_j relu(qi_j . ki); its gradient reaches qi, wi, ki.
  Returns (sum over the chunk's queries of KL(teacher || student), number of queries with a selected key)."""
  logq, rows = student_logq_chunk(meta, qi_blocks, wi_blocks, ki_full, group=group, student=student)
  return kl_from_logq(teacher, meta, logq), rows


def kd_dense_chunk(qa, qic, wic, qpos, qseg, lat, ki, kseg, *, k_block: int, cfg=None):
  """Dense warm-up KL of one query chunk, streamed over key blocks (two passes; no [Tc, S] tensor):
  teacher P = (sum_h softmax_s(z_h) over the visible keys, no sink) L1-normalized, student Q = softmax_s of the
  indexer scores; sum over the chunk's rows of sum_s P (log P - log(Q + eps)) as calculate_indexer_loss.
  qa [Tc, H, 576] and lat [S, 576] carry no gradient; qic [Tc, J, D], wic [Tc, J], ki [S, D] do."""
  tc_, h, _ = qa.shape
  s = lat.shape[0]
  nkb = s // k_block
  qmax = jnp.max(qpos)
  latb = lat.reshape(nkb, k_block, -1)
  kib = ki.reshape(nkb, k_block, -1)
  ksb = kseg.reshape(nkb, k_block)
  fp32 = cfg is not None and getattr(cfg, "dsa_indexer_fp32_scores", False)

  def logits(j):
    kp = j * k_block + jnp.arange(k_block, dtype=jnp.int32)
    vis = (kp[None, :] <= qpos[:, None]) & (ksb[j][None, :] == qseg[:, None])
    z = jnp.einsum("thc,kc->thk", qa, latb[j], preferred_element_type=jnp.float32)
    if fp32:
      a = jnp.einsum(
          "tjd,kd->tkj", qic.astype(jnp.float32), kib[j].astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
      )
    else:
      a = jnp.einsum("tjd,kd->tkj", qic, kib[j], preferred_element_type=jnp.float32)
    sc = jnp.einsum("tkj,tj->tk", jax.nn.relu(a), wic.astype(jnp.float32))
    return jnp.where(vis[:, None, :], z, -jnp.inf), jnp.where(vis, sc, NEG), vis

  # pass 1: per-head teacher lse and the student lse over the visible keys (online); key blocks after the chunk's
  # last query are skipped
  def p1(carry, j):
    def run(c_):
      mt_, lt_, ms_, ls_ = c_
      z, sc, _ = logits(j)
      mtn = jnp.maximum(mt_, jnp.max(z, axis=-1))
      lt_ = lt_ * jnp.exp(mt_ - mtn) + jnp.sum(jnp.exp(z - mtn[..., None]), axis=-1)
      msn = jnp.maximum(ms_, jnp.max(sc, axis=-1))
      ls_ = ls_ * jnp.exp(ms_ - msn) + jnp.sum(jnp.exp(sc - msn[:, None]), axis=-1)
      return mtn, lt_, msn, ls_

    return jax.lax.cond(j * k_block <= qmax, run, lambda c_: c_, carry), None

  big = jnp.float32(-1e30)
  init = (jnp.full((tc_, h), big), jnp.zeros((tc_, h)), jnp.full((tc_,), big), jnp.zeros((tc_,)))
  (mt, lt, ms, ls), _ = jax.lax.scan(jax.checkpoint(p1), init, jnp.arange(nkb))
  lse_t = jax.lax.stop_gradient(mt + jnp.log(jnp.maximum(lt, 1e-30)))  # [Tc, H]
  lse_s = ms + jnp.log(jnp.maximum(ls, 1e-30))  # [Tc]

  # pass 2: teacher P = sum_h exp(z_h - lse_h) / (H + EPS) (the head-summed softmax sums to H over a row) and the
  # KL accumulated term by term, block by block (summing P log P and P log Q apart and subtracting cancels in f32:
  # each is ~log S while their difference, the KL, is near zero)
  def p2(acc, j):
    def run(a_):
      z, sc, vis = logits(j)
      p = jax.lax.stop_gradient(jnp.sum(jnp.exp(z - lse_t[..., None]), axis=1)) / (h + KD_EPS)  # [Tc, kb]
      logq = sc - lse_s[:, None]
      return a_ + jnp.sum(jnp.where(vis, _kl_terms(p, logq), 0.0), axis=-1)

    return jax.lax.cond(j * k_block <= qmax, run, lambda a_: a_, acc), None

  kl, _ = jax.lax.scan(jax.checkpoint(p2), jnp.zeros((tc_,), jnp.float32), jnp.arange(nkb))
  return jnp.sum(kl)


def kd_dense(mi: MeshInfo, cfg, q_abs, c, k_pe, qi, wi, ki_g, seg):
  """Dense warm-up indexer loss (times indexer_loss_scaling_factor): mean over all tokens of the per-row KL, as the
  native calculate_indexer_loss, without its [B, T, S] tensors. q_abs [B, T, H, 576], qi [B, T, J, D], wi [B, T, J],
  seg [B, T] sharded like the activations; c, k_pe, ki_g gather_kv results."""
  act3 = _p(mi.batch_axes, mi.ctx_axis, None)
  act4 = _p(mi.batch_axes, mi.ctx_axis, None, None)
  red = tuple(mi.all_axes)
  qch, kb = cfg.dsa_kd_dense_q_chunk, cfg.dsa_kd_dense_k_block

  def body(q_l, c_l, kpe_l, qi_l, wi_l, ki_l, seg_l):
    tot = jnp.zeros((), jnp.float32)
    for b in range(q_l.shape[0]):
      t = q_l.shape[1]
      rank = _rank(mi)
      qpos = local_token_index(t, mi.cp, rank, mi.load_balanced)
      seg_full = gather_seq(seg_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      lat = jnp.concatenate([c_l[b, 0], kpe_l[b, 0]], axis=-1)
      on_tpu = mi.mesh.devices.flat[0].platform == "tpu"  # CPU meshes (tests) take the XLA form
      if getattr(cfg, "dsa_kd_dense_impl", "pallas") == "pallas" and on_tpu:
        # TensorCore kernels: the teacher tiles stay in VMEM (kernels/dsa/dense_kd.py)
        from maxtext.kernels.dsa import dense_kd  # pylint: disable=import-outside-toplevel

        tot += dense_kd.kd_dense_pallas(
            q_l[b],
            qi_l[b],
            wi_l[b],
            qpos,
            seg_l[b],
            lat,
            ki_l[b, 0],
            seg_full,
            cfg.dsa_kd_dense_q_block,
            min(kb, lat.shape[0]),
        )
        continue
      n = t // min(qch, t)
      qc = min(qch, t)
      xs = (
          q_l[b].reshape(n, qc, *q_l.shape[2:]),
          qi_l[b].reshape(n, qc, *qi_l.shape[2:]),
          wi_l[b].reshape(n, qc, wi_l.shape[-1]),
          qpos.reshape(n, qc),
          seg_l[b].reshape(n, qc),
      )

      def chunk(acc, x):
        qa, qic, wic, qp, qs = x
        return (
            acc + kd_dense_chunk(qa, qic, wic, qp, qs, lat, ki_l[b, 0], seg_full, k_block=min(kb, lat.shape[0]), cfg=cfg),  # pylint: disable=cell-var-from-loop
            None,
        )

      tot_b, _ = jax.lax.scan(chunk, jnp.zeros((), jnp.float32), xs)
      tot += tot_b
    rows = jnp.float32(q_l.shape[0] * q_l.shape[1])
    return (jax.lax.psum(tot, red) / jax.lax.psum(rows, red))[None]

  fn = jax.shard_map(
      body,
      mesh=mi.mesh,
      in_specs=(act4, kv_spec(mi, 4), kv_spec(mi, 4), act4, act3, kv_spec(mi, 4), _p(mi.batch_axes, mi.ctx_axis)),
      out_specs=_p(None),
      check_vma=False,
  )
  return fn(q_abs, c, k_pe, qi, wi, ki_g, seg)[0] * cfg.indexer_loss_scaling_factor


def kd_loss(mi: MeshInfo, cfg, q_abs, c, k_pe, sink, lse, qi, wi, ki, idx, valid):
  """Global mean over rows of the per-row KL (times indexer_loss_scaling_factor), as the native sparse-stage loss,
  and the union-cap statistics. Everything sharded like the activations."""
  act3 = _p(mi.batch_axes, mi.ctx_axis, None)
  act4 = _p(mi.batch_axes, mi.ctx_axis, None, None)
  red = tuple(mi.all_axes)

  def body(q_l, c_l, kpe_l, sink_, lse_l, qi_l, wi_l, ki_l, idx_l, valid_l):
    tot = jnp.zeros((), jnp.float32)
    rows = jnp.zeros((), jnp.float32)
    drop = jnp.zeros((), jnp.float32)
    pairs = jnp.zeros((), jnp.float32)
    for b in range(q_l.shape[0]):
      c_full = gather_seq(c_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      kpe_full = gather_seq(kpe_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      ki_full = gather_seq(ki_l[b], mi.ctx_axis, mi.cp, mi.load_balanced)
      t = q_l.shape[1]
      if getattr(cfg, "dsa_kd_impl", "union") == "union":
        nb = t // cfg.dsa_qb
        kl, d_, p_ = kd_loss_union(
            jax.lax.stop_gradient(q_l[b]),
            jax.lax.stop_gradient(c_full),
            jax.lax.stop_gradient(kpe_full),
            qi_l[b],
            wi_l[b],
            ki_full,
            idx_l[b],
            valid_l[b],
            qb=cfg.dsa_qb,
            cap=kd_union_cap(cfg, c_full.shape[0]),
            group=math.gcd(nb, 16),
        )
        tot += kl
        drop += d_.astype(jnp.float32)
        pairs += p_.astype(jnp.float32)
      else:
        tot += kd_loss_selected(
            jax.lax.stop_gradient(q_l[b]),
            jax.lax.stop_gradient(c_full),
            jax.lax.stop_gradient(kpe_full),
            jax.lax.stop_gradient(sink_),
            lse_l[b],
            qi_l[b],
            wi_l[b],
            ki_full,
            idx_l[b],
            valid_l[b],
            chunk=min(256, t),
        )
      rows += jnp.sum(jnp.any(valid_l[b], axis=-1).astype(jnp.float32))
    loss = jax.lax.psum(tot, red) / jnp.maximum(jax.lax.psum(rows, red), 1.0)
    return jnp.stack(
        [loss, jax.lax.psum(jax.lax.stop_gradient(drop), red), jax.lax.psum(jax.lax.stop_gradient(pairs), red)]
    )

  fn = jax.shard_map(
      body,
      mesh=mi.mesh,
      in_specs=(act4, act3, act3, _p(None), act3, act4, act3, act3, act3, act3),
      out_specs=_p(None),
      check_vma=False,
  )
  out = fn(q_abs, c, k_pe, sink, lse, qi, wi, ki, idx, valid)
  # (scaled loss, [union (block, key) pairs left out by dsa_kd_union_cap, all pairs]) (both 0 for impl='gather')
  return out[0] * cfg.indexer_loss_scaling_factor, jax.lax.stop_gradient(out[1:])
