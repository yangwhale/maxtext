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
# ==============================================================================

"""Exact top-k on SparseCore whose output is the native DSA selection, ordered (`dsa_topk_ordered`).

Adapted from tokamax 0.0.17 `tokamax/_src/ops/topk/pallas_mosaic_tpu_kernel.py` (Apache-2.0, Copyright 2026 Google
LLC): the SparseCore kernel body (`_topk_body`) and `_pick_partition` are copied unchanged, `_sc_topk_direct` also
takes scores already laid out row-major (`shape=`), and the two-stage driver is reduced to what the DSA indexer
needs. The copy pins the two properties below, which tokamax
does not promise (its tests allow any member of a tie) and which this caller relies on:

1. Ties at the k-th value are taken in ascending column order. A stage emits its winners with one sequential scan
   of the row (`emit_whole` / `emit_ranked`: `store_compressed` at a carried offset), and when the k-th value's
   bucket has to be split, the tied keys are ranked by a running count in that scan (`tie_rank`), so the earliest
   columns win. Two stages keep this: stage 1 emits each slice's winners in column order and the slices are laid
   out in column order, so stage 2 scans the candidates in global column order and its tie ranking is again by
   column. Stage 1 cannot drop a key the global rule needs: a slice keeps every key above its local k-th value, and
   if that local k-th value equals the global one, the slice keeps its earliest tied keys, at least as many as the
   global rule takes from it (the global quota of tied keys is k minus the keys above, which is at most k minus the
   slice's keys above).
2. The selected columns come out in ascending order, followed by -1 (rows with fewer than k selectable entries).

The comparison is on the raw f32 bits (monotone integer keys), so it orders values exactly as float comparison does
except that -0.0 ranks below +0.0 (and NaN above +inf / below -inf by sign): callers must not pass -0.0 or NaN where
the native rule's value comparison matters (the DSA score kernel writes zero scores as +0.0). Entries equal to -inf
(and columns at or past `row_lengths`) are never selected. So, with masked scores written as
-inf, the result is exactly the native exact top-k (every visible key above the k-th score, then the tied keys in
position order), ascending, invalid entries at the tail: the DSA indexer contract, with no sort, tie check or
second selection afterwards.
"""

import functools
from typing import Any, cast

import jax
from jax import lax
from jax.experimental import mosaic as _mosaic  # noqa: F401  pylint: disable=unused-import  (jax.experimental.mosaic.OptLevel)
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
import numpy as np

LANES = 16
NUM_BUCKETS = 256
# Largest per-subcore resident slice, in 32-bit words (128KB; double-buffered by
# emit_pipeline to 256KB out of the 512KB tile memory).
MAX_SLICE_WORDS = 32 * 1024
# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8

# ROTATE_ROWS (dsa_topk_rotate_rows): which of the 32 SparseCore lanes takes which row of a wave. Rows are
# query * slices + slice, so with the plain mapping (row = wave * 32 + lane) every lane always gets the same slice;
# under the causal mask the lanes holding the first slices scan full rows while the others are nearly idle, and the
# call waits for the busiest lane. Rotating the slot by the wave number (row = wave * 32 + (lane + wave) % 32) spreads
# the slices over the lanes. Every row is still done by exactly one lane with the same code: bitwise the same.
ROTATE_ROWS = False
# FUSE_TAKE (dsa_topk_fuse_take): the second stage of sparsecore_topk_ordered maps its winners straight to global
# columns: the kernel also gets the row's candidate columns (cand_idx) and its compaction stores cand_idx[slot]
# instead of slot, so the XLA element gather take_along_axis(cand_idx, cand_slots) after it disappears. Pad slots stay
# -1. Same output.
FUSE_TAKE = False

L0_SHIFT = 24
REFINEMENT_LEVELS = ((16, 0xFF), (8, 0xFF), (0, 0xFF))
MONO_MASK = 0x7FFFFFFF
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))


def _cdiv(a, b):
  return (a + b - 1) // b


def _align_to(x, a):
  return _cdiv(x, a) * a


def _cdiv_dyn(x):
  return jnp.right_shift(x + (LANES - 1), 4)


def _topk_body(
    scores_hbm,  # i32[padded_b, slice_len] (fp32 score bits)
    lengths_hbm,  # i32[padded_b, LANES]
    *refs,  # [idx_hbm i32[padded_b, slice_len] (map_idx only)], out_hbm, keys_hbm, glob_vmem, rowbuf_vmem, keybuf_vmem
    map_idx: bool = False,
    b: int,
    n: int,
    k: int,
    slice_len: int,
    num_waves: int,
    write_empty: bool,
):
  """One SparseCore subcore's rows: per row, radix passes over the score bits (histogram, prefix sum, bucket of the
  k-th value), then the winners in ascending column order (see sparsecore_topk_ordered)."""
  # `keys_hbm` is i32[padded_b, k]: the fp32 score bits of each winner, paired
  # slot for slot with out_hbm, so the caller need not gather the scores back.
  del write_empty
  if map_idx:  # map_idx: winners are written as idx_hbm[row, slot] (the candidates' global columns) instead of slot
    idx_hbm, out_hbm, keys_hbm, glob_vmem, rowbuf_vmem, keybuf_vmem = refs
  else:
    idx_hbm = None
    out_hbm, keys_hbm, glob_vmem, rowbuf_vmem, keybuf_vmem = refs

  num_subcores = 16
  num_sc_cores = 2
  core = lax.axis_index("core")
  sub = lax.axis_index("subcore")
  flat = core * num_subcores + sub

  def slot_of(w):  # ROTATE_ROWS: lane `flat` takes row w * 32 + (flat + w) % 32 of wave w
    return (flat + w) % (num_sc_cores * num_subcores) if ROTATE_ROWS else flat

  lane_iota = jnp.arange(LANES, dtype=jnp.int32)
  neg_inf_key = jnp.int32(KEY_NEG_INF)

  def vec_at(ref, idx):
    return ref[pl.ds(idx, LANES)][0]

  def monotone_key(bits):
    m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
    return jnp.bitwise_xor(bits, m)

  def key_window(prefix, shift):
    """Scalar bounds of the key range ``key >> shift == prefix``.

    Returns ``(lo_excl, hi_incl)`` so that a bucket test is two plain compares
    against loop-invariant scalars, with no per-element shift:

      ``key >> shift >= prefix``  <=>  ``key > lo_excl``
      ``key >> shift >  prefix``  <=>  ``key > hi_incl``

    Both bounds are floored at the ``-inf`` sentinel key, so ``key > lo_excl``
    also rejects ``-inf`` and the poisoned tail lanes. That lets every scan
    below drop its separate validity test.
    """
    lo = jnp.left_shift(prefix, shift)
    hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
    return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

  def zero_hist(bound):
    def body(i):
      glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

    plsc.parallel_loop(0, bound, unroll=8)(body)

  def hist_add(bucket, mask):
    """Accumulates one chunk's bucket counts into the histogram."""
    # ``dup`` counts occurrences inclusive of the element itself, so at a
    # ``last`` position it already holds the chunk's total for that bucket.
    dup, last = plsc.scan_count(bucket, mask=mask)
    plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)

  def scan_glob(bound):
    def body(i, carry):
      c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + carry
      glob_vmem[pl.ds(i * LANES, LANES)] = c
      return c[LANES - 1]

    return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)  # pytype: disable=bad-argument-type

  def find_bucket(bound, thresh):
    def body(i, cnt):
      below = glob_vmem[pl.ds(i * LANES, LANES)] <= thresh
      return cnt + plsc.all_reduce_population_count(below)[0]

    return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)  # pytype: disable=bad-argument-type

  def pipeline_step(scores_vmem, len_slice_vmem, *step_refs):
    if map_idx:
      idx_vmem, out_vmem, keys_vmem = step_refs
    else:
      idx_vmem = None
      out_vmem, keys_vmem = step_refs
    w = pl.program_id(0)
    row = w * (num_sc_cores * num_subcores) + slot_of(w)
    active = row < b
    eff_len = jnp.minimum(vec_at(len_slice_vmem, 0), n)
    eff_len = jnp.where(active, eff_len, 0)

    i_hi = jnp.where(eff_len > 0, jnp.minimum(slice_len, eff_len), 0)
    walk_chunks = _cdiv_dyn(i_hi)

    zero_hist(NUM_BUCKETS // LANES)

    @pl.when(i_hi > 0)
    def _():
      # Poison the ragged lanes of the final chunk with -inf once, so that no
      # later scan has to re-test ``j < i_hi``.
      tail = (walk_chunks - 1) * LANES
      scores_vmem[pl.ds(tail, LANES)] = jnp.where(
          tail + lane_iota < i_hi,
          scores_vmem[pl.ds(tail, LANES)],
          jnp.int32(BITS_NEG_INF),
      )

      # Convert to monotone keys in place and histogram the top byte in the
      # same pass, so the slice is read once instead of twice.
      def hist0_body(i):
        key = monotone_key(scores_vmem[pl.ds(i * LANES, LANES)])
        scores_vmem[pl.ds(i * LANES, LANES)] = key
        bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
        hist_add(bucket, key > neg_inf_key)

      plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

    total = scan_glob(NUM_BUCKETS // LANES)
    keep_all = total <= k

    b_star = find_bucket(NUM_BUCKETS // LANES, total - k)
    cum_at = vec_at(glob_vmem, b_star)
    cum_lo = jnp.where(b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0)
    c_hi = total - cum_at
    cnt = cum_at - cum_lo
    quota = k - c_hi

    prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
    shift = jnp.int32(L0_SHIFT)
    done = keep_all | (quota == cnt)

    for lvl_shift, lvl_mask in REFINEMENT_LEVELS:
      hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
      zero_hist(hist_bound)
      active_walk = jnp.where(done, 0, walk_chunks)
      lo_excl, hi_incl = key_window(prefix, shift)

      def ref_body(
          i,
          lvl_shift=lvl_shift,
          lvl_mask=lvl_mask,
          lo_excl=lo_excl,
          hi_incl=hi_incl,
      ):
        key = scores_vmem[pl.ds(i * LANES, LANES)]
        match = (key > lo_excl) & (key <= hi_incl)
        bucket = jnp.bitwise_and(jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask))
        hist_add(bucket, match)

      plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)

      sub_total = scan_glob(hist_bound)
      b2 = find_bucket(hist_bound, sub_total - quota)
      cum_at2 = vec_at(glob_vmem, b2)
      cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
      c_above2 = sub_total - cum_at2
      cnt2 = cum_at2 - cum_lo2
      quota2 = quota - c_above2

      width = shift - lvl_shift
      new_prefix = jnp.left_shift(prefix, width) | b2
      new_done = done | (quota2 == cnt2) | (quota2 == 0)

      prefix = jnp.where(done, prefix, new_prefix)
      shift = jnp.where(done, shift, jnp.int32(lvl_shift))
      c_hi = jnp.where(done, c_hi, c_hi + c_above2)
      quota = jnp.where(done, quota, quota2)
      cnt = jnp.where(done, cnt, cnt2)
      done = new_done

    my_take = jnp.where(keep_all, 0, quota)

    def fill_body(i):
      rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
      # Padding slots must read back as -inf, the same value the
      # caller used to substitute for a -1 index.
      keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), BITS_NEG_INF, jnp.int32)

    fill_bound = jnp.where(total < k, k // LANES, 0)
    plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

    # The winning set is ``key >> shift >= prefix`` minus however many of the
    # boundary-bucket ties do not fit in the quota. Ranking those ties costs a
    # per-chunk cumsum plus a second serial carry, but it is only needed when
    # the quota splits the bucket -- i.e. when the boundary score is an exact
    # fp32 duplicate. Whenever the bucket is taken whole (which includes
    # ``keep_all``) or dropped whole, selection collapses to one compare
    # against a loop-invariant scalar.
    lo_excl, hi_incl = key_window(prefix, shift)
    take_all_ties = keep_all | (my_take >= cnt)
    gate = jnp.where(take_all_ties, lo_excl, hi_incl)
    whole_bucket = take_all_ties | (my_take <= 0)
    emit_chunks = jnp.where(active, walk_chunks, 0)

    def emit(i, woff, key, sel):
      plsc.store_compressed(
          rowbuf_vmem.at[pl.ds(woff, LANES)],
          idx_vmem[pl.ds(i * LANES, LANES)] if map_idx else i * LANES + lane_iota,
          mask=sel,
      )
      # monotone_key is an involution, so this recovers the original
      # fp32 bits. Same woff and same mask, so the two compactions
      # stay aligned slot for slot.
      plsc.store_compressed(
          keybuf_vmem.at[pl.ds(woff, LANES)],
          monotone_key(key),
          mask=sel,
      )
      return woff + plsc.all_reduce_population_count(sel)[0]

    def emit_whole(i, woff):
      key = scores_vmem[pl.ds(i * LANES, LANES)]
      return emit(i, woff, key, key > gate)

    plsc.parallel_loop(
        0,
        jnp.where(whole_bucket, emit_chunks, 0),
        unroll=SCAN_UNROLL,
        carry=jnp.int32(0),
    )(
        emit_whole
    )  # pytype: disable=bad-argument-type

    def emit_ranked(i, carry):
      woff, rank = carry
      key = scores_vmem[pl.ds(i * LANES, LANES)]
      in_set = key > lo_excl
      strict = key > hi_incl
      # ``strict`` implies ``in_set``, so the difference is the tie mask.
      tie_rank = plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32)) + rank
      sel = strict | (in_set & (tie_rank <= my_take))
      return emit(i, woff, key, sel), tie_rank[LANES - 1]

    plsc.parallel_loop(
        0,
        jnp.where(whole_bucket, 0, emit_chunks),
        unroll=4,
        carry=(jnp.int32(0), jnp.int32(0)),
    )(emit_ranked)

    def copy_out(i):
      out_vmem[pl.ds(i * LANES, LANES)] = rowbuf_vmem[pl.ds(i * LANES, LANES)]
      keys_vmem[pl.ds(i * LANES, LANES)] = keybuf_vmem[pl.ds(i * LANES, LANES)]

    plsc.parallel_loop(0, k // LANES, unroll=4)(copy_out)

  cores_per_chip = num_sc_cores * num_subcores
  buf_count = 1 if num_waves == 1 else 2
  in_specs = (
      pl.BlockSpec(
          (slice_len,),
          lambda w: (w * cores_per_chip + slot_of(w),),
          pipeline_mode=pl.Buffered(buf_count),
      ),
      pl.BlockSpec(
          (LANES,),
          lambda w: (w * cores_per_chip + slot_of(w),),
          pipeline_mode=pl.Buffered(buf_count),
      ),
  ) + (
      (
          pl.BlockSpec(
              (slice_len,),
              lambda w: (w * cores_per_chip + slot_of(w),),
              pipeline_mode=pl.Buffered(buf_count),
          ),
      )
      if map_idx
      else ()
  )
  out_specs = (
      pl.BlockSpec(
          (k,),
          lambda w: (w * cores_per_chip + slot_of(w),),
          pipeline_mode=pl.Buffered(buf_count),
      ),
      pl.BlockSpec(
          (k,),
          lambda w: (w * cores_per_chip + slot_of(w),),
          pipeline_mode=pl.Buffered(buf_count),
      ),
  )
  pltpu.emit_pipeline(
      pipeline_step,
      grid=(num_waves,),
      in_specs=in_specs,
      out_specs=out_specs,
  )(scores_hbm, lengths_hbm, *((idx_hbm,) if map_idx else ()), out_hbm, keys_hbm)


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n]
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    write_empty: bool = True,
    scheduling_group_id: int | None = None,
    shape: tuple[int, int] | None = None,
    idx: jax.Array | None = None,  # i32[b, n]: return idx[row, slot] instead of slot (FUSE_TAKE)
) -> tuple[jax.Array, jax.Array]:
  """Single-stage lock-free SparseCore top-k on 32 subcores.

  (maxtext) ``shape=(b, n)``: ``scores`` is any array whose row-major element order is the [b, n] rows (e.g. the
  [b, n / 128, 128] output of a kernel); it is only flattened, so a layout that already is row-major in HBM is not
  copied.

  ``scores`` may be f32 or the same values already bitcast to i32; the kernel
  compares raw bits either way.

  Returns each winner's score as i32 bits, paired slot-for-slot with the
  returned indices, and the bits of ``-inf`` in the pad slots.
  """
  b, n = scores.shape if shape is None else shape
  if scores.size != b * n:
    raise ValueError(f"_sc_topk_direct: {scores.shape} does not hold {b} x {n} scores")
  info = pltpu.get_tpu_info()
  sc = info.sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore is not available")

  words = scores if scores.dtype == jnp.int32 else jax.lax.bitcast_convert_type(scores, jnp.int32)
  slice_len = _align_to(n, LANES)
  num_waves = _cdiv(b, 32)
  padded_b = num_waves * 32
  pad_b = padded_b - b
  pad_n = slice_len - n
  if pad_b > 0 or pad_n > 0:
    words = jnp.pad(words.reshape(b, n), ((0, pad_b), (0, pad_n)))

  if idx is not None:
    idx = idx.astype(jnp.int32).reshape(b, n)
    if pad_b > 0 or pad_n > 0:
      idx = jnp.pad(idx, ((0, pad_b), (0, pad_n)), constant_values=-1)
  lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
  lengths_2d = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1)))

  mesh = plsc.VectorSubcoreMesh(
      num_cores=sc.num_cores,
      num_subcores=sc.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  slot_type = jax.ShapeDtypeStruct((padded_b * k,), jnp.int32)
  out_type = (slot_type, slot_type)

  scratch_types = (
      pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),
      pltpu.VMEM((k + LANES,), jnp.int32),
      pltpu.VMEM((k + LANES,), jnp.int32),
  )

  out = pl.kernel(  # pylint: disable=too-many-function-args
      functools.partial(
          _topk_body,
          b=b,
          n=n,
          k=k,
          slice_len=slice_len,
          num_waves=num_waves,
          write_empty=write_empty,
          map_idx=idx is not None,
      ),
      out_type=out_type,
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=True,
          needs_layout_passes=False,
          opt_level=jax.experimental.mosaic.OptLevel.O3,
      ),
      scratch_types=scratch_types,
      mesh=mesh,
      name=f"sc_topk_direct_b{b}_n{n}_k{k}" + ("_idx" if idx is not None else ""),
  )(words.reshape(-1), lengths_2d.reshape(-1), *((idx.reshape(-1),) if idx is not None else ()))
  if scheduling_group_id is not None:
    out = xla_metadata.set_xla_metadata(out, _scheduling_group_id=scheduling_group_id)
  slots, keys = cast(Any, out)  # pyrefly: ignore[not-iterable]
  slots_2d = slots.reshape(padded_b, k)[:b]
  keys_2d = keys.reshape(padded_b, k)[:b]
  return slots_2d, keys_2d


def _pick_partition(b: int, n: int, k: int) -> int:
  """Picks the power-of-two partition factor P (1..32) per row to maximize

  subcore utilization across all 32 subcores while fitting in VMEM.
  """
  p_min = _cdiv(n, MAX_SLICE_WORDS)
  p = 1
  while p < p_min:
    p *= 2

  max_p = 32 // b if b < 32 else 1
  while p * 2 <= max_p:
    next_np = n // (p * 2)
    if next_np >= k and next_np >= LANES and (n % (p * 2)) == 0:
      p *= 2
    else:
      break
  return p


def sparsecore_topk_ordered(scores, k: int, row_lengths=None, *, scheduling_group_id=None, shape=None):
  """scores f32[b, n] -> i32[b, k]: the selected columns in ascending order, -1 padded at the tail.

  Selection: the k largest entries of each row's first row_lengths[r] columns (default n), -inf never selected; a tie
  at the k-th value is broken by column (earliest first). Values are ranked by their bits: no -0.0 / NaN in scores
  (see the module docstring). n and k must be multiples of 16, 0 < k <= 4096.
  shape=(b, n): scores is any array holding the rows in row-major element order (it is only flattened).
  scheduling_group_id: XLA scheduling group of the first (largest) SparseCore pass.
  """
  if scores.dtype not in (jnp.float32, jnp.int32) or (shape is None and scores.ndim != 2):
    raise ValueError(
        f"sparsecore_topk_ordered: scores must be 2-D f32 (or its i32 bits), got {scores.shape} {scores.dtype}"
    )
  b, n = scores.shape if shape is None else shape
  if n % LANES or k % LANES or not 0 < k <= 4096:
    raise ValueError(f"sparsecore_topk_ordered: n={n} and k={k} must be multiples of {LANES}, 0 < k <= 4096")
  if k > n:
    raise ValueError(f"sparsecore_topk_ordered: k={k} > n={n}")
  row_lengths = jnp.full((b,), n, jnp.int32) if row_lengths is None else row_lengths.astype(jnp.int32)
  p = _pick_partition(b, n, k)
  if p == 1:
    slots, _ = _sc_topk_direct(scores, k, row_lengths, scheduling_group_id=scheduling_group_id, shape=(b, n))
    return slots
  # stage 1: P column slices per row, each slice's top-k_p in column order
  n_p = n // p
  k_p = min(k, n_p)
  offsets = jnp.arange(p, dtype=jnp.int32) * n_p
  lengths_p = jnp.clip(row_lengths[:, None] - offsets[None, :], 0, n_p).reshape(b * p)
  local_slots, cand_scores = _sc_topk_direct(
      scores, k_p, lengths_p, scheduling_group_id=scheduling_group_id, shape=(b * p, n_p)
  )
  # candidates in global column order (pad slots carry -inf bits and are never selected again)
  cand_idx = jnp.where(local_slots.reshape(b, p, k_p) < 0, -1, offsets[None, :, None] + local_slots.reshape(b, p, k_p))
  cand_idx = cand_idx.reshape(b, p * k_p)
  cand_lengths = jnp.where(row_lengths > 0, jnp.int32(p * k_p), jnp.int32(0))
  if p * k_p > MAX_SLICE_WORDS:
    cand_slots = sparsecore_topk_ordered(cand_scores.reshape(b, p * k_p), k, cand_lengths)
  elif FUSE_TAKE:  # the second stage writes cand_idx[slot] itself (pad slots -1)
    # the same candidate columns, built on the flat [b, p * k_p] rows: a [b, p, k_p] broadcast of the slice offsets
    # comes out of the TensorCore in a tiled layout the SparseCore kernel would need converted
    flat_slots = local_slots.reshape(b, p * k_p)
    col_off = (jnp.arange(p * k_p, dtype=jnp.int32) // k_p) * n_p
    flat_idx = jnp.where(flat_slots < 0, -1, flat_slots + col_off[None, :])
    out, _ = _sc_topk_direct(cand_scores.reshape(b, p * k_p), k, cand_lengths, idx=flat_idx)
    return out
  else:
    cand_slots, _ = _sc_topk_direct(cand_scores.reshape(b, p * k_p), k, cand_lengths)
  out = jnp.take_along_axis(cand_idx, jnp.maximum(cand_slots, 0), axis=1)
  return jnp.where(cand_slots >= 0, out, -1)


def topk_ordered_reference(scores, k: int, row_lengths=None):
  """The same contract in plain JAX (any backend; used on CPU and as the test oracle). Value comparison: identical
  to the SparseCore select on inputs without -0.0 / NaN."""
  _, n = scores.shape
  col = jnp.arange(n, dtype=jnp.int32)[None, :]
  ok = scores > -jnp.inf
  if row_lengths is not None:
    ok = ok & (col < row_lengths.astype(jnp.int32)[:, None])
  s = jnp.where(ok, scores, -jnp.inf)
  # the k-th largest selectable value (-inf when fewer than k are selectable)
  kth = -jnp.sort(-s, axis=-1)[:, k - 1 : k]
  gt = ok & (s > kth)
  eq = ok & (s == kth)
  need = k - jnp.sum(gt, axis=-1, keepdims=True, dtype=jnp.int32)
  sel = gt | (eq & (jnp.cumsum(eq, axis=-1, dtype=jnp.int32) <= need))
  key = jnp.where(sel, col, n)
  out = -jax.lax.top_k(-key, k)[0]
  return jnp.where(out < n, out, -1).astype(jnp.int32)
