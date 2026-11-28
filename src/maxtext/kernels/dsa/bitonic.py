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

"""Row-wise bitonic sort / merge of int32 rows on TensorCore (one row in VMEM per grid step; each network stage is a
register pass: partner via a roll along sublanes or lanes, then min / max / select)."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128


def _require(cond, msg):
  """Argument check that survives python -O (an assert does not) and reports what was passed."""
  if not cond:
    raise ValueError(msg)


INTERPRET = False  # tests on CPU


def _stage(x, d, size, ri, ci, rl):
  """One compare-exchange stage of the bitonic network at distance d inside blocks of `size` (min / max with the partner
  element; rows roll along sublanes for d >= 128, lanes below)."""
  rows = x.shape[0]
  if d >= LANES:
    dr = d // LANES
    up = pltpu.roll(x, rows - dr, 0)  # x[r + dr]
    down = pltpu.roll(x, dr, 0)  # x[r - dr]
    upper = (ri & dr) != 0
  else:
    up = pltpu.roll(x, LANES - d, 1)
    down = pltpu.roll(x, d, 1)
    upper = (ci & d) != 0
  partner = jnp.where(upper, down, up)
  if size >= LANES:
    asc = (rl & (size // LANES)) == 0
  else:
    asc = (ci & size) == 0
  keep_min = upper != asc  # lower element of an ascending pair (or upper of a descending pair) keeps the min
  return jnp.where(keep_min, jnp.minimum(x, partner), jnp.maximum(x, partner))


def _kernel(x_ref, o_ref, *, n, first_size):
  """Sort each n-long row of the block (g rows stacked), starting from bitonic blocks of first_size (merge of sorted
  runs)."""
  x = x_ref[0]
  rows = x.shape[0]  # g sequences of n // LANES rows each, stacked
  ri = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
  ci = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 1)
  rl = ri & (n // LANES - 1)  # row index inside its sequence (directions are per sequence)
  size = first_size
  while size <= n:
    d = size // 2
    while d >= 1:
      x = _stage(x, d, size, ri, ci, rl)
      d //= 2
    size *= 2
  o_ref[0] = x


def sort_rows(x, *, run=1, interpret=False, g=1):
  """Ascending sort of each row of int32 x [B, n] (n power of 2, >= 1024). With run > 1 the row must consist of
  sorted runs of length run alternating ascending / descending (bitonic merge levels only)."""
  b, n = x.shape
  _require(n % (8 * LANES) == 0 and n & (n - 1) == 0, f"sort_rows: row length {n} must be a power of 2 >= {8 * LANES}")
  _require(b % g == 0, f"sort_rows: {b} rows not divisible by the row group {g}")
  rows = n // LANES * g
  out = pl.pallas_call(
      functools.partial(_kernel, n=n, first_size=2 * run),
      grid=(b // g,),
      in_specs=[pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0))],
      out_specs=pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0)),
      out_shape=jax.ShapeDtypeStruct((b // g, rows, LANES), x.dtype),
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.PARALLEL,)),
      interpret=interpret or INTERPRET,
      name="dsa_bitonic_rows",
  )(x.reshape(b // g, rows, LANES))
  return out.reshape(b, n)


def merge_sorted_runs(x, run, *, interpret=False, g=1):
  """x [B, n] made of ascending runs of length run -> ascending rows (odd runs reversed, then bitonic merge levels)."""
  b, n = x.shape
  y = x.reshape(b, n // (2 * run), 2, run)
  y = jnp.concatenate([y[:, :, :1], y[:, :, 1:, ::-1]], axis=2).reshape(b, n)
  return sort_rows(y, run=run, interpret=interpret, g=g)


def _stage_kv(k, v, d, size, ri, ci, rl):
  """_stage on (key, value) pairs: the value follows its key; equal keys keep their own value."""
  rows = k.shape[0]
  if d >= LANES:
    dr = d // LANES
    ku, kd = pltpu.roll(k, rows - dr, 0), pltpu.roll(k, dr, 0)
    vu, vd = pltpu.roll(v, rows - dr, 0), pltpu.roll(v, dr, 0)
    upper = (ri & dr) != 0
  else:
    ku, kd = pltpu.roll(k, LANES - d, 1), pltpu.roll(k, d, 1)
    vu, vd = pltpu.roll(v, LANES - d, 1), pltpu.roll(v, d, 1)
    upper = (ci & d) != 0
  kp = jnp.where(upper, kd, ku)
  vp = jnp.where(upper, vd, vu)
  asc = ((rl & (size // LANES)) == 0) if size >= LANES else ((ci & size) == 0)
  keep_min = upper != asc
  take_partner = jnp.where(keep_min, kp < k, kp > k)  # keys are unique per row except sentinels (ties keep own)
  return jnp.where(take_partner, kp, k), jnp.where(take_partner, vp, v)


def _kernel_kv(k_ref, v_ref, ko_ref, vo_ref, *, n):
  """Sort each n-long row of keys, carrying the values along (full bitonic sort)."""
  k, v = k_ref[0], v_ref[0]
  rows = k.shape[0]
  ri = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
  ci = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 1)
  rl = ri & (n // LANES - 1)
  size = 2
  while size <= n:
    d = size // 2
    while d >= 1:
      k, v = _stage_kv(k, v, d, size, ri, ci, rl)
      d //= 2
    size *= 2
  ko_ref[0] = k
  vo_ref[0] = v


def sort_kv_rows(keys, vals, *, g=1, interpret=False):
  """Sort each row of int32 keys [B, n] ascending, carrying int32 vals. Equal keys may come out in any order, so
  use it where equal keys carry equal values (e.g. sentinels with value 0)."""
  b, n = keys.shape
  _require(
      n % (8 * LANES) == 0 and n & (n - 1) == 0 and b % g == 0,
      f"bitonic: row length {n} must be a power of 2 >= {8 * LANES} and {b} rows divisible by the row group {g}",
  )
  rows = n // LANES * g
  spec = pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0))
  ko, vo = pl.pallas_call(
      functools.partial(_kernel_kv, n=n),
      grid=(b // g,),
      in_specs=[spec, spec],
      out_specs=[spec, spec],
      out_shape=[
          jax.ShapeDtypeStruct((b // g, rows, LANES), keys.dtype),
          jax.ShapeDtypeStruct((b // g, rows, LANES), vals.dtype),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.PARALLEL,)),
      interpret=interpret or INTERPRET,
      name="dsa_bitonic_kv",
  )(keys.reshape(b // g, rows, LANES), vals.reshape(b // g, rows, LANES))
  return ko.reshape(b, n), vo.reshape(b, n)


def _shl(x, s, ci, rows):
  """y[i] = x[i + s] in row-major order of the (rows, LANES) tile (wraps; callers mask the tail)."""
  if s >= LANES:
    return pltpu.roll(x, rows - s // LANES, 0)
  a = pltpu.roll(x, LANES - s, 1)  # x[r, (c + s) mod LANES]
  b = pltpu.roll(a, rows - 1, 0)  # x[r + 1, (c + s) mod LANES]
  return jnp.where(ci < LANES - s, a, b)


def _shr(x, s, ci, rows):
  """y[i] = x[i - s] in row-major order (wraps; callers mask the head)."""
  if s >= LANES:
    return pltpu.roll(x, s // LANES, 0)
  a = pltpu.roll(x, s, 1)  # x[r, (c - s) mod LANES]
  b = pltpu.roll(a, 1, 0)  # x[r - 1, (c - s) mod LANES]
  return jnp.where(ci >= s, a, b)


def _kernel_compact(k_ref, v_ref, f_ref, ko_ref, vo_ref, *, n, empty):
  """Stable compaction of each row: entries with keep = 1 move to the front in order, the tail is (empty, 0)."""
  k, v, keep = k_ref[0], v_ref[0], f_ref[0]
  rows = k.shape[0]
  ri = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
  ci = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 1)
  fi = (ri & (n // LANES - 1)) * LANES + ci  # position inside its sequence
  hole = 1 - keep
  incl = hole  # inclusive prefix count of holes (Hillis-Steele)
  s = 1
  while s < n:
    incl = incl + jnp.where(fi >= s, _shr(incl, s, ci, rows), 0)
    s *= 2
  d = incl - hole  # how far a kept element moves left
  occ = keep
  k = jnp.where(occ == 1, k, empty)
  v = jnp.where(occ == 1, v, 0)
  s, bit = 1, 0
  while s < n:  # move by 2^bit where that bit of d is set; low bits first, never collides (d is non-decreasing)
    mv = occ & jnp.right_shift(d, bit) & 1
    inc = jnp.where(fi + s < n, _shl(mv, s, ci, rows), 0)
    stay = occ & (1 - mv)
    k = jnp.where(inc == 1, _shl(k, s, ci, rows), jnp.where(stay == 1, k, empty))
    v = jnp.where(inc == 1, _shl(v, s, ci, rows), jnp.where(stay == 1, v, 0))
    d = jnp.where(inc == 1, _shl(d, s, ci, rows), d)
    occ = inc | stay
    s, bit = s * 2, bit + 1
  ko_ref[0] = k
  vo_ref[0] = v


def compact_rows(keys, vals, keep, *, empty, g=1, interpret=False):
  """Stable compaction of each row: the kept (keys, vals) move to the front in order, the rest become (empty, 0).
  log2(n) shift stages plus a log2(n) prefix count instead of a full sort. int32 [B, n], n power of 2 >= 1024."""
  b, n = keys.shape
  _require(
      n % (8 * LANES) == 0 and n & (n - 1) == 0 and b % g == 0,
      f"bitonic: row length {n} must be a power of 2 >= {8 * LANES} and {b} rows divisible by the row group {g}",
  )
  rows = n // LANES * g
  spec = pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0))
  ko, vo = pl.pallas_call(
      functools.partial(_kernel_compact, n=n, empty=empty),
      grid=(b // g,),
      in_specs=[spec, spec, spec],
      out_specs=[spec, spec],
      out_shape=[jax.ShapeDtypeStruct((b // g, rows, LANES), jnp.int32)] * 2,
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.PARALLEL,)),
      interpret=interpret or INTERPRET,
      name="dsa_compact_rows",
  )(
      keys.reshape(b // g, rows, LANES),
      vals.reshape(b // g, rows, LANES),
      keep.astype(jnp.int32).reshape(b // g, rows, LANES),
  )
  return ko.reshape(b, n), vo.reshape(b, n)


def _compact_body(k, v, keep, fi, ci, rows, n, empty):
  """Compaction by a prefix count of the holes and log2(n) left-shift stages (each kept entry moves by its hole
  count)."""
  hole = 1 - keep
  incl = hole
  s = 1
  while s < n:
    incl = incl + jnp.where(fi >= s, _shr(incl, s, ci, rows), 0)
    s *= 2
  d = incl - hole
  occ = keep
  k = jnp.where(occ == 1, k, empty)
  v = jnp.where(occ == 1, v, 0)
  s, bit = 1, 0
  while s < n:
    mv = occ & jnp.right_shift(d, bit) & 1
    inc = jnp.where(fi + s < n, _shl(mv, s, ci, rows), 0)
    stay = occ & (1 - mv)
    k = jnp.where(inc == 1, _shl(k, s, ci, rows), jnp.where(stay == 1, k, empty))
    v = jnp.where(inc == 1, _shl(v, s, ci, rows), jnp.where(stay == 1, v, 0))
    d = jnp.where(inc == 1, _shl(d, s, ci, rows), d)
    occ = inc | stay
    s, bit = s * 2, bit + 1
  return k, v


def _kernel_union(x_ref, ko_ref, vo_ref, *, n, run, r_bits, qb, num_keys, empty):
  """Merge the sorted runs of packed key / query words, OR the membership bits of each run of equal keys into its first
  slot, compact (see union_rows)."""
  x = x_ref[0]
  rows = x.shape[0]
  ri = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
  ci = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 1)
  rl = ri & (n // LANES - 1)
  fi = rl * LANES + ci
  size = 2 * run  # merge levels only: the row is runs of length `run`, alternating ascending / descending
  while size <= n:
    d = size // 2
    while d >= 1:
      x = _stage(x, d, size, ri, ci, rl)
      d //= 2
    size *= 2
  skey = jnp.right_shift(x, r_bits)
  mem = jnp.left_shift(1, x & ((1 << r_bits) - 1))
  step = 1
  while step < qb:  # suffix OR inside each run of equal keys, by doubling
    sk = jnp.where(fi + step < n, _shl(skey, step, ci, rows), -1)
    mm = jnp.where(fi + step < n, _shl(mem, step, ci, rows), 0)
    mem = mem | jnp.where(sk == skey, mm, 0)
    step *= 2
  prev = jnp.where(fi >= 1, _shr(skey, 1, ci, rows), -1)
  keep = ((skey != prev) & (skey < num_keys)).astype(jnp.int32)
  ko_ref[0], vo_ref[0] = _compact_body(skey, mem, keep, fi, ci, rows, n, empty)


def union_rows(packed, run, *, r_bits, qb, num_keys, empty, g=1, interpret=False):
  """One kernel per row group: merge the sorted runs of packed = key << r_bits | r, OR the membership bits of each
  run of equal keys, keep each run's first slot, compact. Returns (ukey, umem) [B, n]; tail = (empty, 0)."""
  b, n = packed.shape
  _require(
      n % (8 * LANES) == 0 and n & (n - 1) == 0 and b % g == 0,
      f"bitonic: row length {n} must be a power of 2 >= {8 * LANES} and {b} rows divisible by the row group {g}",
  )
  y = packed.reshape(b, n // (2 * run), 2, run)
  y = jnp.concatenate([y[:, :, :1], y[:, :, 1:, ::-1]], axis=2).reshape(b, n)
  rows = n // LANES * g
  spec = pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0))
  ko, vo = pl.pallas_call(
      functools.partial(_kernel_union, n=n, run=run, r_bits=r_bits, qb=qb, num_keys=num_keys, empty=empty),
      grid=(b // g,),
      in_specs=[spec],
      out_specs=[spec, spec],
      out_shape=[jax.ShapeDtypeStruct((b // g, rows, LANES), jnp.int32)] * 2,
      compiler_params=pltpu.CompilerParams(dimension_semantics=(pltpu.PARALLEL,)),
      interpret=interpret or INTERPRET,
      name="dsa_union_rows",
  )(y.reshape(b // g, rows, LANES))
  return ko.reshape(b, n), vo.reshape(b, n)
