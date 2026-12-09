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

"""Pallas GDN kernels (interpret mode) vs the float32 pure-JAX chunked GDN, incl. packed segments."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from maxtext.m3.models.qwen3_8_flash_next import gdn_pallas
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m
import numpy as np


def _inputs(seed, b, s, h_k, h, d):
  ks = jax.random.split(jax.random.PRNGKey(seed), 6)
  q = jax.random.normal(ks[0], (b, s, h_k, d))
  k = jax.random.normal(ks[1], (b, s, h_k, d))
  v = jax.random.normal(ks[2], (b, s, h, d))
  beta = jax.nn.sigmoid(jax.random.normal(ks[3], (b, s, h)))
  rate = jnp.exp(jax.random.uniform(ks[4], (h,), minval=-3.0, maxval=1.0))
  g = -rate * jax.nn.softplus(jax.random.normal(ks[5], (b, s, h)))
  return q, k, v, g, beta


def _segments(s):
  # Row 0: three documents with an inner padding run before the third; row 1: a document continued across an
  # inner padding run, then tail padding.
  r0 = np.concatenate([np.full(70, 1), np.full(50, 2), np.zeros(10), np.full(s - 130, 3)])
  r1 = np.concatenate([np.full(64, 5), np.zeros(5), np.full(s - 89, 5), np.zeros(20)])
  return jnp.asarray(np.stack([r0, r1]), jnp.int32)


def _rel_l2(a, r):
  a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
  return np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30)


class GdnPallasTest(parameterized.TestCase):

  @parameterized.product(seq=(192, 150), packed=(False, True), pallas_backward=(True, False))
  def test_matches_jax_reference(self, seq, packed, pallas_backward):
    self._check(seq, packed, pallas_backward)

  @parameterized.product(packed=(False, True))
  def test_hbm_state_backward(self, packed):
    # Forces the backward variant that streams chunk states through HBM instead of the VMEM stash.
    budget = gdn_pallas.FUSED_BWD_STATE_VMEM_BYTES
    gdn_pallas.FUSED_BWD_STATE_VMEM_BYTES = 0
    try:
      self._check(192, packed, True)
    finally:
      gdn_pallas.FUSED_BWD_STATE_VMEM_BYTES = budget

  def _check(self, seq, packed, pallas_backward):
    b, h_k, h, d = 2, 2, 4, 128
    q, k, v, g, beta = _inputs(seq, b, seq, h_k, h, d)
    seg = _segments(seq) if packed else None

    def ref(*args):
      return m.jax_chunk_gated_delta_rule(*args, chunk_size=64, segment_ids=seg)[0]

    def ker(*args):
      return m.pallas_chunk_gated_delta_rule(
          *args, chunk_size=64, segment_ids=seg, interpret=True, pallas_backward=pallas_backward
      )

    out_ref, out = jax.jit(ref)(q, k, v, g, beta), jax.jit(ker)(q, k, v, g, beta)
    self.assertLess(_rel_l2(out, out_ref), 1e-6)
    ct = jax.random.normal(jax.random.PRNGKey(1), out_ref.shape)
    grads_ref = jax.grad(lambda *a: jnp.sum(ref(*a) * ct), argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)
    grads = jax.grad(lambda *a: jnp.sum(ker(*a) * ct), argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)
    for name, gk, gr in zip(("dq", "dk", "dv", "dg", "dbeta"), grads, grads_ref):
      self.assertLess(_rel_l2(gk, gr), 1e-5, msg=name)


if __name__ == "__main__":
  absltest.main()
