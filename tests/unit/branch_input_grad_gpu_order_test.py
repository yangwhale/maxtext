# Copyright 2023–2026 Google LLC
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

"""branch_input_grad_gpu_order: a branch input's gradient is summed over its uses in bf16, in Megatron-Core's order.

- The switch helper: off by default, off for float32 inputs, parts select attention / moe.
- RoutedAndSharedMoE with stub routed / shared blocks: off, the block's three uses get one input and the gradient is
  whatever JAX's transpose gives; on, the input gradient equals the GPU order written out in numpy (ml_dtypes bf16):
  acc = r(c_routed); acc = r(acc + r(c_router)); acc = r(acc + r(c_shared)), bit for bit, and the forward is unchanged.
"""

import types
import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.layers import mhc, moe

BF = ml_dtypes.bfloat16
T, D = 32, 48


def _bf(v):
  return np.asarray(v, np.float32).astype(BF).astype(np.float32)


def _cfg(on, parts="all"):
  return types.SimpleNamespace(branch_input_grad_gpu_order=on, branch_input_grad_gpu_order_parts=parts)


class HelperTest(unittest.TestCase):

  def test_selection(self):
    self.assertFalse(mhc.branch_input_grad_gpu_order(_cfg(False), jnp.bfloat16, "attention"))
    self.assertFalse(mhc.branch_input_grad_gpu_order(_cfg(True), jnp.float32, "attention"))
    self.assertTrue(mhc.branch_input_grad_gpu_order(_cfg(True), jnp.bfloat16, "attention"))
    self.assertTrue(mhc.branch_input_grad_gpu_order(_cfg(True), jnp.bfloat16, "moe"))
    self.assertTrue(mhc.branch_input_grad_gpu_order(_cfg(True, "attention"), jnp.bfloat16, "attention"))
    self.assertFalse(mhc.branch_input_grad_gpu_order(_cfg(True, "attention"), jnp.bfloat16, "moe"))
    self.assertFalse(mhc.branch_input_grad_gpu_order(_cfg(True, "moe"), jnp.bfloat16, "attention"))
    self.assertFalse(mhc.branch_input_grad_gpu_order(types.SimpleNamespace(), jnp.bfloat16, "moe"))


class _Block:
  """RoutedAndSharedMoE.__call__ on stub sub-blocks: each use scales its input by a float32 vector, so each use's
  cotangent is the upstream gradient times that vector (float32), rounded to bf16 by the transpose of the cast."""

  def __init__(self, cfg, a, b, c):
    self.config = cfg
    self.a, self.b, self.c = a, b, c

  def routed_moe(self, inputs, gate_inputs=None, **_):
    g = inputs if gate_inputs is None else gate_inputs
    routed = (inputs.astype(jnp.float32) * self.a).astype(jnp.bfloat16)
    router = (g.astype(jnp.float32) * self.b).astype(jnp.bfloat16)
    return routed + router, None, None

  def shared_experts(self, inputs, **_):
    return (inputs.astype(jnp.float32) * self.c).astype(jnp.bfloat16)


class MoEInputTest(unittest.TestCase):

  def setUp(self):
    rng = np.random.default_rng(0)
    self.x = jnp.asarray(_bf(rng.standard_normal((T, D))), jnp.bfloat16)
    self.a, self.b, self.c = (jnp.asarray(rng.uniform(0.3, 3.0, (D,)).astype(np.float32)) for _ in range(3))
    self.g = jnp.asarray(_bf(rng.standard_normal((T, D))), jnp.bfloat16)

  def _run(self, on):
    blk = _Block(_cfg(on), self.a, self.b, self.c)
    f = lambda x: moe.RoutedAndSharedMoE.__call__(blk, x)[0]  # pylint: disable=unnecessary-lambda-assignment
    y, vjp = jax.vjp(jax.jit(f), self.x)
    return y, vjp(self.g)[0]

  def test_forward_unchanged(self):
    y_off, _ = self._run(False)
    y_on, _ = self._run(True)
    np.testing.assert_array_equal(np.asarray(y_off, np.float32), np.asarray(y_on, np.float32))

  def test_gradient_is_gpu_order(self):
    _, dx = self._run(True)
    g = np.asarray(self.g, np.float32)
    c_routed, c_router, c_shared = (_bf(g * np.asarray(v)) for v in (self.a, self.b, self.c))
    acc = _bf(_bf(c_routed) + _bf(c_router))
    acc = _bf(acc + _bf(c_shared))
    self.assertEqual(dx.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(dx, np.float32), acc)

  def test_parts_attention_leaves_moe_alone(self):
    blk = _Block(_cfg(True, "attention"), self.a, self.b, self.c)
    f = lambda x: moe.RoutedAndSharedMoE.__call__(blk, x)[0]  # pylint: disable=unnecessary-lambda-assignment
    jaxpr = str(jax.make_jaxpr(jax.grad(lambda x: f(x).astype(jnp.float32).sum()))(self.x))
    self.assertNotIn("reduce_precision", jaxpr)
    blk.config = _cfg(True)
    jaxpr_on = str(jax.make_jaxpr(jax.grad(lambda x: f(x).astype(jnp.float32).sum()))(self.x))
    self.assertIn("reduce_precision", jaxpr_on)


if __name__ == "__main__":
  unittest.main()
