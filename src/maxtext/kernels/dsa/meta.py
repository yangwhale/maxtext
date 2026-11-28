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

"""Union metadata for the DSA sparse MLA kernel (query block = "expert", union KV rows = "tokens").

All integer work, computed outside the custom_vjp (as the MoE routing metadata is) and shared by the forward and
backward kernels. Two levels, like gmm_v2's group sizes + in-kernel gm_id table:

1. union_core: per query block b (QB consecutive queries) the sorted unique union of its valid top-k indices and a
   membership bit mask per union slot (bit r <=> query r of the block selected it), laid out in SEG-long chunks:
     ukey [NB, NC, SEG] int32 (slots past |U_b| hold BIG), umem [NB, NC, 1, SEG] int32 (0 there), usize [NB].
   Cost on v7x (32K, QB 8, k 2048): one sort + run-OR + one two-operand sort, ~6.4 ms; no scatter (two scatters of
   8.4M elements cost 52 ms in the first version).
2. seg_table: the flat list of segments the kernel grid walks (dynamic length num_seg, static cap). With num_parts > 1
   (backward) each block's union is also split by key range into parts of part_size keys; segments are ordered
   part-major, then block. Per segment: group (= part * NB + block, or block when num_parts == 1), part, start slot
   inside the block's union row, and the number of valid slots. Kernels read their rows straight out of ukey / umem
   through index_maps (no per-segment copy).
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

BIG = 2**30


def require(cond, msg):
  """Argument check that survives python -O (an assert does not) and reports what was passed."""
  if not cond:
    raise ValueError(msg)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class UnionMeta:
  """Union metadata of one query chunk: per-block unions and the segment table the kernels walk (see the module
  docstring)."""

  ukey: jax.Array  # [NB, NC, SEG]
  umem: jax.Array  # [NB, NC, 1, SEG]
  usize: jax.Array  # [NB]
  seg_group: jax.Array  # [cap]
  seg_part: jax.Array  # [cap]
  seg_start: jax.Array  # [cap]
  seg_count: jax.Array  # [cap]
  num_seg: jax.Array  # []
  qb: int = dataclasses.field(metadata={"static": True})
  seg: int = dataclasses.field(metadata={"static": True})
  num_seg_cap: int = dataclasses.field(metadata={"static": True})
  num_parts: int = dataclasses.field(default=1, metadata={"static": True})
  part_size: int = dataclasses.field(default=0, metadata={"static": True})
  num_keys: int = dataclasses.field(default=0, metadata={"static": True})
  # optional per-segment arrays precomputed once per layer group (v4): staged row of every slot, membership per
  # segment, scatter keys and per-block scatter ranges
  x_rows: jax.Array | None = None
  x_mem: jax.Array | None = None
  x_keys: jax.Array | None = None
  x_ranges: jax.Array | None = None
  x_ranges_fine: jax.Array | None = None

  @property
  def nb(self):
    return self.ukey.shape[0]


def union_core(idx, valid, num_keys: int, qb: int, seg: int):
  """(ukey [NB, NC, SEG], umem [NB, NC, 1, SEG], usize [NB]): sorted unique union of every query block's valid indices and
  its membership bits (XLA reference; the fast path is sparse_mla_sc._union_core_fast)."""
  t, k = idx.shape
  require(t % qb == 0, f"union_core: {t} queries not divisible by the query block {qb}")
  require(qb <= 32, f"union_core: membership bits are an int32, query block must be <= 32, got {qb}")
  nb, n = t // qb, qb * k
  r_bits = max(1, (qb - 1).bit_length())
  require(
      (num_keys + 1) << r_bits < 2**31,
      f"union_core: {num_keys} keys with a query block of {qb} overflow the 31-bit key/query packing",
  )
  key = jnp.where(valid, idx, num_keys).astype(jnp.int32).reshape(nb, qb, k)
  r = jnp.broadcast_to(jnp.arange(qb, dtype=jnp.int32)[None, :, None], key.shape)
  packed = jnp.sort(((key << r_bits) | r).reshape(nb, n), axis=-1)
  skey = packed >> r_bits
  bit = jnp.left_shift(1, packed & ((1 << r_bits) - 1)).astype(jnp.int32)
  is_new = jnp.concatenate([jnp.ones((nb, 1), bool), skey[:, 1:] != skey[:, :-1]], axis=1) & (skey < num_keys)
  mem = bit  # run start's membership = OR of its run (a run has at most qb entries, one per query)
  for d in range(1, qb):
    sk = jnp.pad(skey[:, d:], ((0, 0), (0, d)), constant_values=-1)
    bt = jnp.pad(bit[:, d:], ((0, 0), (0, d)))
    mem = mem | jnp.where(sk == skey, bt, 0)
  ukey, umem = jax.lax.sort((jnp.where(is_new, skey, BIG), mem), dimension=1, num_keys=1)
  umem = jnp.where(ukey < num_keys, umem, 0)
  usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
  nc = -(-n // seg) + 2  # two spare chunks: the backward reads a two-chunk window
  pad = nc * seg - n
  ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=BIG).reshape(nb, nc, seg)
  umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
  return ukey, umem, usize


def seg_table(ukey, usize, num_keys: int, seg: int, num_parts: int = 1, num_seg_cap: int | None = None):
  """Segment table over the blocks' unions (num_parts key-range parts per block): group / part / start / count per segment,
  the dynamic segment count and the static capacity."""
  nb, nc, _ = ukey.shape
  n = (nc - 2) * seg
  part_size = -(-num_keys // num_parts)
  part_size = -(-part_size // 8) * 8
  if num_parts == 1:
    pstart = jnp.zeros((nb,), jnp.int32)
    pcount = usize
  else:
    bounds = jnp.arange(num_parts + 1, dtype=jnp.int32) * part_size
    pos = jax.vmap(lambda row: jnp.searchsorted(row, bounds, side="left"))(ukey.reshape(nb, -1)).astype(jnp.int32)
    pstart = pos[:, :-1].T.reshape(-1)  # group g = p * nb + b
    pcount = (pos[:, 1:] - pos[:, :-1]).T.reshape(-1)
  nseg_g = (pcount + seg - 1) // seg
  if num_parts == 1:
    nseg_g = jnp.maximum(nseg_g, 1)  # an empty block still gets one (all-masked) segment so it writes its output
  cum = jnp.cumsum(nseg_g)
  ng = num_parts * nb
  cap = num_seg_cap if num_seg_cap is not None else nb * (-(-n // seg)) + (num_parts - 1) * nb
  # capacity: segments past cap are dropped (caller must detect cum[-1] > cap and replay with a bigger cap, as the MoE
  # buffer does); kernels never index past cap
  num_seg = jnp.minimum(cum[-1], cap).astype(jnp.int32)
  s_ids = jnp.arange(cap, dtype=jnp.int32)
  grp = jnp.minimum(jnp.searchsorted(cum, s_ids, side="right"), ng - 1).astype(jnp.int32)
  j = s_ids - (cum[grp] - nseg_g[grp])
  real = s_ids < num_seg
  j = jnp.where(real, j, 0)
  start = pstart[grp] + j * seg
  count = jnp.where(real, jnp.clip(pcount[grp] - j * seg, 0, seg), 0).astype(jnp.int32)
  return {
      "seg_group": grp,
      "seg_part": (grp // nb).astype(jnp.int32),
      "seg_start": start.astype(jnp.int32),
      "seg_count": count,
      "num_seg": num_seg,
      "num_seg_cap": cap,
      "part_size": part_size,
  }


def needed_segments(usize, seg: int):
  """Segments the forward needs (num_parts == 1): compare with num_seg_cap to detect overflow."""
  return jnp.sum(jnp.maximum((usize + seg - 1) // seg, 1))


def union_meta(
    idx, valid, num_keys: int, qb: int, seg: int, num_parts: int = 1, num_seg_cap: int | None = None, core=None
) -> UnionMeta:
  ukey, umem, usize = core if core is not None else union_core(idx, valid, num_keys, qb, seg)
  tb = seg_table(ukey, usize, num_keys, seg, num_parts, num_seg_cap)
  return UnionMeta(
      ukey=ukey,
      umem=umem,
      usize=usize,
      seg_group=tb["seg_group"],
      seg_part=tb["seg_part"],
      seg_start=tb["seg_start"],
      seg_count=tb["seg_count"],
      num_seg=tb["num_seg"],
      qb=qb,
      seg=seg,
      num_seg_cap=tb["num_seg_cap"],
      num_parts=num_parts,
      part_size=tb["part_size"],
      num_keys=num_keys,
  )


def segments_dense(m: UnionMeta):
  """Debug / P1 helper: materialize per-segment rows [cap, SEG] (-1 for pad slots) and membership [cap, SEG]."""
  nb = m.nb
  flat_k = m.ukey.reshape(nb, -1)
  flat_m = m.umem.reshape(nb, -1)
  b = m.seg_group % nb
  pos = m.seg_start[:, None] + jnp.arange(m.seg, dtype=jnp.int32)[None, :]
  ok = jnp.arange(m.seg)[None, :] < m.seg_count[:, None]
  rows = jnp.where(ok, flat_k[b[:, None], pos], -1)
  mem = jnp.where(ok, flat_m[b[:, None], pos], 0)
  return rows, mem


def pack_latent(c: jax.Array, k_pe: jax.Array) -> jax.Array:
  """[S,512] bf16 + [S,64] bf16 -> [S,288] uint32.

  Word l < 256 = (c[l] | c[l+256] << 16); word 256 + j = (kpe[j] | kpe[j+32] << 16).
  The low halves are lo = [c[:, :256], kpe[:, :32]], the high halves hi = [c[:, 256:], kpe[:, 32:]]."""
  lo = jnp.concatenate([c[:, :256], k_pe[:, :32]], axis=1)
  hi = jnp.concatenate([c[:, 256:], k_pe[:, 32:]], axis=1)
  return jax.lax.bitcast_convert_type(jnp.stack([lo, hi], axis=-1).astype(jnp.bfloat16), jnp.uint32)


def split_q(q_abs: jax.Array) -> tuple[jax.Array, jax.Array]:
  """[..., 576] -> (qlo, qhi) [..., 288] matching pack_latent's halves."""
  return (
      jnp.concatenate([q_abs[..., :256], q_abs[..., 512:544]], axis=-1),
      jnp.concatenate([q_abs[..., 256:512], q_abs[..., 544:576]], axis=-1),
  )


def part_bounds(ukey, usize, num_keys: int, num_parts: int):
  """Per (part, block) start slot and count of the block's union keys inside the part (group g = p * NB + b)."""
  nb = ukey.shape[0]
  part_size = -(-num_keys // num_parts)
  part_size = -(-part_size // 8) * 8
  if num_parts == 1:
    return jnp.zeros((nb,), jnp.int32), usize.astype(jnp.int32), part_size
  bounds = jnp.arange(num_parts + 1, dtype=jnp.int32) * part_size
  pos = jax.vmap(lambda row: jnp.searchsorted(row, bounds, side="left"))(ukey.reshape(nb, -1)).astype(jnp.int32)
  return pos[:, :-1].T.reshape(-1), (pos[:, 1:] - pos[:, :-1]).T.reshape(-1), part_size
