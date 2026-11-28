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

"""Dense warm-up indexer loss as TensorCore kernels (the streamed XLA form is layers/dsa_sparse.kd_dense_chunk).

Per query: teacher P = sum_h softmax_s(z_h) over the visible keys (no sink) / (H + EPS), z_h = q_abs_h . [c, k_pe];
student Q = softmax_s(sc), sc_s = sum_j w_j relu(qi_j . k_s); loss = sum_s P (log(P + EPS) - log(Q + EPS)) as
calculate_indexer_loss. The teacher is O(T S H 576) per pass and dominates; the XLA form writes its [rows, keys]
logits to HBM and back, these kernels keep every tile in VMEM. Grid (query blocks, key blocks); key blocks past a
query block's last visible key are skipped (their index is clamped, so nothing is fetched).

- pass 1 (forward): per (query, head) teacher lse and per query student lse, online over key blocks;
- pass 2 (forward): the KL of every query, and c = sum_s P Q / (Q + EPS) for the backward;
- backward, d sc_s = -Q_s (P_s / (Q_s + EPS) - c): one kernel over query blocks (d qi, d w), one over key blocks
  (d k); both recompute the teacher tile (no [T, S] tensor is kept).
The teacher takes no gradient (q_abs, latents stop-gradient); the gradient reaches qi, w, k.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-8  # maxtext.utils.globals.EPS (calculate_indexer_loss)
_LOG_EPS = -18.420680743952367  # log(EPS)
_BIG = -1e30


def _vis(qpos, qseg, kseg, kb, bk):
  """(BQ, BK) visible: causal by position and same segment. qpos / qseg (BQ, 1), kseg (1, BK)."""
  kpos = kb * bk + jax.lax.broadcasted_iota(jnp.int32, (1, bk), 1)
  return (kpos <= qpos) & (kseg == qseg)


def _rows(x, h):
  """(BQ, BK) -> (BQ * H, BK): each query's row repeated for its H heads (rows are query-major)."""
  bq, bk = x.shape
  return jnp.broadcast_to(x[:, None, :], (bq, h, bk)).reshape(bq * h, bk)


def _tiles(qa_ref, lat_ref, qi_ref, ki_ref, wi_ref, qpos_ref, qseg_ref, kseg_ref, kb, *, heads, bk):
  """Teacher logits z (R, BK) f32 masked to -inf, student scores sc (BQ, BK) masked to -inf, ReLU input a, vis."""
  bq = wi_ref.shape[1]
  vis = _vis(qpos_ref[0], qseg_ref[0], kseg_ref[0], kb, bk)
  z = jax.lax.dot_general(qa_ref[0], lat_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
  z = jnp.where(_rows(vis, heads), z, -jnp.inf)
  a = jax.lax.dot_general(qi_ref[0], ki_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
  j = a.shape[0] // bq
  w = wi_ref[0]  # (BQ, J) f32
  sc = jnp.sum(jnp.maximum(a, 0.0).reshape(bq, j, bk) * w[:, :, None], axis=1)
  sc = jnp.where(vis, sc, -jnp.inf)
  return z, sc, a, vis


def _teacher(z, lse_t, heads):
  """P (BQ, BK) from the masked logits and the per-row lse (R, 1)."""
  r, bk = z.shape
  p = jnp.exp(z - lse_t)
  return jnp.sum(p.reshape(r // heads, heads, bk), axis=1) * (1.0 / (heads + EPS))


def _p1_kernel(
    kend_ref,
    qa_ref,
    qi_ref,
    wi_ref,
    qpos_ref,
    qseg_ref,
    lat_ref,
    ki_ref,
    kseg_ref,
    lt_out,
    ls_out,
    mt,
    lt,
    ms,
    ls,
    *,
    heads,
    bk,
):
  """Pass 1, one (query block, key block) tile: online per-(query, head) teacher lse and per-query student lse over
  the visible keys."""
  qb, kb = pl.program_id(0), pl.program_id(1)

  @pl.when(kb == 0)
  def _():
    mt[...] = jnp.full(mt.shape, _BIG, jnp.float32)
    lt[...] = jnp.zeros_like(lt)
    ms[...] = jnp.full(ms.shape, _BIG, jnp.float32)
    ls[...] = jnp.zeros_like(ls)

  @pl.when(kb < kend_ref[qb])
  def _():
    z, sc, _, _ = _tiles(qa_ref, lat_ref, qi_ref, ki_ref, wi_ref, qpos_ref, qseg_ref, kseg_ref, kb, heads=heads, bk=bk)
    m0 = mt[...]
    m1 = jnp.maximum(m0, jnp.max(z, axis=1, keepdims=True))
    lt[...] = lt[...] * jnp.exp(m0 - m1) + jnp.sum(jnp.exp(z - m1), axis=1, keepdims=True)
    mt[...] = m1
    s0 = ms[...]
    s1 = jnp.maximum(s0, jnp.max(sc, axis=1, keepdims=True))
    ls[...] = ls[...] * jnp.exp(s0 - s1) + jnp.sum(jnp.exp(sc - s1), axis=1, keepdims=True)
    ms[...] = s1

  @pl.when(kb == pl.num_programs(1) - 1)
  def _():
    lt_out[0] = mt[...] + jnp.log(jnp.maximum(lt[...], 1e-30))
    ls_out[0] = ms[...] + jnp.log(jnp.maximum(ls[...], 1e-30))


def _p2_kernel(
    kend_ref,
    qa_ref,
    qi_ref,
    wi_ref,
    qpos_ref,
    qseg_ref,
    lat_ref,
    ki_ref,
    kseg_ref,
    lset_ref,
    lses_ref,
    kl_out,
    c_out,
    kl,
    cc,
    *,
    heads,
    bk,
):
  """Pass 2: the KL of every query against the pass-1 statistics, and c = sum_s P Q / (Q + EPS) for the backward."""
  qb, kb = pl.program_id(0), pl.program_id(1)

  @pl.when(kb == 0)
  def _():
    kl[...] = jnp.zeros_like(kl)
    cc[...] = jnp.zeros_like(cc)

  @pl.when(kb < kend_ref[qb])
  def _():
    z, sc, _, vis = _tiles(qa_ref, lat_ref, qi_ref, ki_ref, wi_ref, qpos_ref, qseg_ref, kseg_ref, kb, heads=heads, bk=bk)
    p = _teacher(z, lset_ref[0], heads)
    logq = jnp.minimum(sc - lses_ref[0], 0.0)
    q = jnp.exp(logq)
    term = jnp.where(vis, p * (jnp.log(p + EPS) - jnp.logaddexp(logq, _LOG_EPS)), 0.0)
    kl[...] += jnp.sum(term, axis=1, keepdims=True)
    cc[...] += jnp.sum(jnp.where(vis, p * q / (q + EPS), 0.0), axis=1, keepdims=True)

  @pl.when(kb == pl.num_programs(1) - 1)
  def _():
    kl_out[0] = kl[...]
    c_out[0] = cc[...]


def _dsc(
    qa_ref, qi_ref, wi_ref, qpos_ref, qseg_ref, lat_ref, ki_ref, kseg_ref, lset_ref, lses_ref, c_ref, kb, *, heads, bk
):
  """d loss / d (ReLU input a) (BQ * J, BK) and d loss / d sc (BQ, BK) of one tile; also relu(a)."""
  z, sc, a, vis = _tiles(qa_ref, lat_ref, qi_ref, ki_ref, wi_ref, qpos_ref, qseg_ref, kseg_ref, kb, heads=heads, bk=bk)
  p = _teacher(z, lset_ref[0], heads)
  q = jnp.exp(jnp.minimum(sc - lses_ref[0], 0.0))
  dsc = jnp.where(vis, -q * (p / (q + EPS) - c_ref[0]), 0.0)  # (BQ, BK)
  bq = dsc.shape[0]
  j = a.shape[0] // bq
  w = wi_ref[0]
  ra = jnp.maximum(a, 0.0)
  da = jnp.where(a > 0, (dsc[:, None, :] * w[:, :, None]).reshape(bq * j, bk), 0.0)
  return da, dsc, ra


def _dq_kernel(
    kend_ref,
    qa_ref,
    qi_ref,
    wi_ref,
    qpos_ref,
    qseg_ref,
    lat_ref,
    ki_ref,
    kseg_ref,
    lset_ref,
    lses_ref,
    c_ref,
    dqi_out,
    dw_out,
    dqi,
    dw,
    *,
    heads,
    bk,
):
  """Backward over query blocks: d qi and d w from d sc = -Q (P / (Q + EPS) - c), teacher tile recomputed."""
  qb, kb = pl.program_id(0), pl.program_id(1)

  @pl.when(kb == 0)
  def _():
    dqi[...] = jnp.zeros_like(dqi)
    dw[...] = jnp.zeros_like(dw)

  @pl.when(kb < kend_ref[qb])
  def _():
    da, dsc, ra = _dsc(
        qa_ref,
        qi_ref,
        wi_ref,
        qpos_ref,
        qseg_ref,
        lat_ref,
        ki_ref,
        kseg_ref,
        lset_ref,
        lses_ref,
        c_ref,
        kb,
        heads=heads,
        bk=bk,
    )
    bq = dsc.shape[0]
    j = ra.shape[0] // bq
    dqi[...] += jnp.dot(da.astype(ki_ref.dtype), ki_ref[...], preferred_element_type=jnp.float32)
    dw[...] += jnp.sum(ra.reshape(bq, j, bk) * dsc[:, None, :], axis=2)

  @pl.when(kb == pl.num_programs(1) - 1)
  def _():
    dqi_out[0] = dqi[...]
    dw_out[0] = dw[...]


def _dk_kernel(
    qmax_ref,
    qa_ref,
    qi_ref,
    wi_ref,
    qpos_ref,
    qseg_ref,
    lat_ref,
    ki_ref,
    kseg_ref,
    lset_ref,
    lses_ref,
    c_ref,
    dk_out,
    dk,
    *,
    heads,
    bk,
):
  """Backward over key blocks: d k from d sc, teacher tile recomputed; query blocks past a key block's causal reach
  are skipped."""
  kb, qb = pl.program_id(0), pl.program_id(1)

  @pl.when(qb == 0)
  def _():
    dk[...] = jnp.zeros_like(dk)

  @pl.when(kb * bk <= qmax_ref[qb])
  def _():
    da, _, _ = _dsc(
        qa_ref,
        qi_ref,
        wi_ref,
        qpos_ref,
        qseg_ref,
        lat_ref,
        ki_ref,
        kseg_ref,
        lset_ref,
        lses_ref,
        c_ref,
        kb,
        heads=heads,
        bk=bk,
    )
    dk[...] += jax.lax.dot_general(
        da.astype(qi_ref.dtype), qi_ref[0], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

  @pl.when(qb == pl.num_programs(1) - 1)
  def _():
    dk_out[...] = dk[...]


def _specs(r, rj, d, c, bq, j, bk, dk, *, key_major=False):
  """BlockSpecs of (qa, qi, wi, qpos, qseg, lat, ki, kseg) for a (query block, key block) grid with the key index
  clamped to the query block's last needed key block (scalar prefetch 0); key_major: grid (key, query), no clamp."""
  if key_major:
    qm = lambda kb, qb, *_: (qb, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
    km = lambda kb, qb, *_: (kb, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
    k3 = lambda kb, qb, *_: (kb, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  else:
    qm = lambda qb, kb, ke: (qb, 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
    km = lambda qb, kb, ke: (jnp.minimum(kb, ke[qb] - 1), 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
    k3 = lambda qb, kb, ke: (jnp.minimum(kb, ke[qb] - 1), 0, 0)  # noqa: E731  pylint: disable=unnecessary-lambda-assignment
  return [
      pl.BlockSpec((1, r, c), qm),
      pl.BlockSpec((1, rj, d), qm),
      pl.BlockSpec((1, bq, j), qm),
      pl.BlockSpec((1, bq, 1), qm),
      pl.BlockSpec((1, bq, 1), qm),
      pl.BlockSpec((bk, c), km),
      pl.BlockSpec((bk, dk), km),
      pl.BlockSpec((1, 1, bk), k3),
  ], qm


def _prep(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq, bk):
  """Kernel operands in block shape and the static dimensions (raises on lengths that are not block multiples)."""
  t, h, c = qa.shape
  s = lat.shape[0]
  j, d = qi.shape[1], qi.shape[2]
  if t % bq or s % bk:
    raise ValueError(f"dense KD kernels: {t} queries / {s} keys not divisible by the blocks {bq} / {bk}")
  nq, nk = t // bq, s // bk
  qmax = jnp.max(qpos.reshape(nq, bq), axis=1).astype(jnp.int32)
  kend = jnp.clip(qmax // bk + 1, 1, nk).astype(jnp.int32)
  ins = (
      qa.reshape(nq, bq * h, c),
      qi.reshape(nq, bq * j, d),
      wi.astype(jnp.float32).reshape(nq, bq, j),
      qpos.astype(jnp.int32).reshape(nq, bq, 1),
      qseg.astype(jnp.int32).reshape(nq, bq, 1),
      lat,
      ki,
      kseg.astype(jnp.int32).reshape(nk, 1, bk),
  )
  return ins, (t, h, c, s, j, d, nq, nk, qmax, kend)


def _cp(semantics):
  return pltpu.CompilerParams(dimension_semantics=semantics, vmem_limit_bytes=63 * 2**20)


def _forward(ins, dims, bq, bk, interpret):
  """Passes 1 and 2: per-query KL [nq, bq, 1] and the statistics the backward needs."""
  _, h, c, _, j, d, nq, nk, _, kend = dims
  r, rj = bq * h, bq * j
  specs, qm = _specs(r, rj, d, c, bq, j, bk, d)
  arb = (pltpu.PARALLEL, pltpu.ARBITRARY)
  lse_t, lse_s = pl.pallas_call(
      functools.partial(_p1_kernel, heads=h, bk=bk),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(nq, nk),
          in_specs=specs,
          out_specs=[pl.BlockSpec((1, r, 1), qm), pl.BlockSpec((1, bq, 1), qm)],
          scratch_shapes=[pltpu.VMEM((r, 1), jnp.float32)] * 2 + [pltpu.VMEM((bq, 1), jnp.float32)] * 2,
      ),
      out_shape=[jax.ShapeDtypeStruct((nq, r, 1), jnp.float32), jax.ShapeDtypeStruct((nq, bq, 1), jnp.float32)],
      compiler_params=_cp(arb),
      interpret=interpret,
      name="dsa_kd_dense_p1",
  )(kend, *ins)
  kl, cc = pl.pallas_call(
      functools.partial(_p2_kernel, heads=h, bk=bk),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(nq, nk),
          in_specs=specs + [pl.BlockSpec((1, r, 1), qm), pl.BlockSpec((1, bq, 1), qm)],
          out_specs=[pl.BlockSpec((1, bq, 1), qm), pl.BlockSpec((1, bq, 1), qm)],
          scratch_shapes=[pltpu.VMEM((bq, 1), jnp.float32)] * 2,
      ),
      out_shape=[jax.ShapeDtypeStruct((nq, bq, 1), jnp.float32)] * 2,
      compiler_params=_cp(arb),
      interpret=interpret,
      name="dsa_kd_dense_p2",
  )(kend, *ins, lse_t, lse_s)
  return kl, (lse_t, lse_s, cc)


def _backward(ins, dims, stats, bq, bk, interpret):
  """d qi [T, J, D], d w [T, J], d k [S, D] (f32) from the saved statistics."""
  t, h, c, s, j, d, nq, nk, qmax, kend = dims
  r, rj = bq * h, bq * j
  lse_t, lse_s, cc = stats
  specs, qm = _specs(r, rj, d, c, bq, j, bk, d)
  st_specs = [pl.BlockSpec((1, r, 1), qm), pl.BlockSpec((1, bq, 1), qm), pl.BlockSpec((1, bq, 1), qm)]
  dqi, dw = pl.pallas_call(
      functools.partial(_dq_kernel, heads=h, bk=bk),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(nq, nk),
          in_specs=specs + st_specs,
          out_specs=[pl.BlockSpec((1, rj, d), qm), pl.BlockSpec((1, bq, j), qm)],
          scratch_shapes=[pltpu.VMEM((rj, d), jnp.float32), pltpu.VMEM((bq, j), jnp.float32)],
      ),
      out_shape=[jax.ShapeDtypeStruct((nq, rj, d), jnp.float32), jax.ShapeDtypeStruct((nq, bq, j), jnp.float32)],
      compiler_params=_cp((pltpu.PARALLEL, pltpu.ARBITRARY)),
      interpret=interpret,
      name="dsa_kd_dense_dq",
  )(kend, *ins, lse_t, lse_s, cc)
  kspecs, kqm = _specs(r, rj, d, c, bq, j, bk, d, key_major=True)
  kst = [pl.BlockSpec((1, r, 1), kqm), pl.BlockSpec((1, bq, 1), kqm), pl.BlockSpec((1, bq, 1), kqm)]
  dk = pl.pallas_call(
      functools.partial(_dk_kernel, heads=h, bk=bk),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(nk, nq),
          in_specs=kspecs + kst,
          out_specs=pl.BlockSpec((bk, d), lambda kb, qb, *_: (kb, 0)),
          scratch_shapes=[pltpu.VMEM((bk, d), jnp.float32)],
      ),
      out_shape=jax.ShapeDtypeStruct((s, d), jnp.float32),
      compiler_params=_cp((pltpu.PARALLEL, pltpu.ARBITRARY)),
      interpret=interpret,
      name="dsa_kd_dense_dk",
  )(qmax, *ins, lse_t, lse_s, cc)
  return dqi.reshape(t, j, d), dw.reshape(t, j), dk


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
def kd_dense_pallas(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq=8, bk=512, interpret=False):
  """Sum over the queries of the dense warm-up KL (same value as layers/dsa_sparse.kd_dense_chunk over all queries).
  qa [T, H, 576], lat [S, 576] (no gradient), qi [T, J, D], wi [T, J], ki [S, D], qpos / qseg [T], kseg [S]."""
  ins, dims = _prep(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq, bk)
  kl, _ = _forward(ins, dims, bq, bk, interpret)
  return jnp.sum(kl)


RESIDUAL_NAME = "dsa_residuals"  # checkpoint name of the forward statistics (a remat policy that saves it skips both
# forward passes in the backward: they only produce these statistics)


def _fwd(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq, bk, interpret):
  from jax.ad_checkpoint import checkpoint_name  # pylint: disable=import-outside-toplevel

  ins, dims = _prep(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq, bk)
  kl, stats = _forward(ins, dims, bq, bk, interpret)
  if RESIDUAL_NAME:
    stats = tuple(checkpoint_name(x, RESIDUAL_NAME) for x in stats)
  return jnp.sum(kl), (qa, qi, wi, qpos, qseg, lat, ki, kseg, stats)


def _bwd(bq, bk, interpret, res, g):
  qa, qi, wi, qpos, qseg, lat, ki, kseg, stats = res
  ins, dims = _prep(qa, qi, wi, qpos, qseg, lat, ki, kseg, bq, bk)
  dqi, dw, dk = _backward(ins, dims, stats, bq, bk, interpret)
  g = jnp.asarray(g, jnp.float32)
  return (None, (g * dqi).astype(qi.dtype), (g * dw).astype(wi.dtype), None, None, None, (g * dk).astype(ki.dtype), None)


kd_dense_pallas.defvjp(_fwd, _bwd)
