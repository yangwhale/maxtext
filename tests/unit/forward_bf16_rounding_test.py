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

"""forward_bf16_rounding: reduce_precision at the forward bf16 roundings XLA may elide under excess precision.

- The switch helper: off by default, off for float32, parts select one site.
- round_to_dtype on a float32 value equals the ml_dtypes bf16 cast; it is a no-op on bf16 values.
- RoutedMoE.apply_ffn_activation (stub self): on adds one reduce_precision on act x up and its value is the bf16 grid
  value of the off path (bit for bit); off and parts that exclude it leave the jaxpr unchanged.
"""

import types
import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.common import common_types as ctypes
from maxtext.layers import linears, moe


def _cfg(on, parts="all", **kw):
  return types.SimpleNamespace(forward_bf16_rounding=on, forward_bf16_rounding_parts=parts, **kw)


class HelperTest(unittest.TestCase):

  def test_selection(self):
    for part in ("attn_gate", "fc1", "expert_actup"):
      self.assertFalse(linears.forward_bf16_rounding(_cfg(False), jnp.bfloat16, part))
      self.assertFalse(linears.forward_bf16_rounding(_cfg(True), jnp.float32, part))
      self.assertTrue(linears.forward_bf16_rounding(_cfg(True), jnp.bfloat16, part))
      self.assertTrue(linears.forward_bf16_rounding(_cfg(True, part), jnp.bfloat16, part))
    self.assertFalse(linears.forward_bf16_rounding(_cfg(True, "fc1"), jnp.bfloat16, "attn_gate"))
    self.assertFalse(linears.forward_bf16_rounding(types.SimpleNamespace(), jnp.bfloat16, "fc1"))

  def test_round_to_dtype(self):
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    got = np.asarray(jax.jit(lambda v: linears.round_to_dtype(v, jnp.bfloat16))(x))
    np.testing.assert_array_equal(got, x.astype(ml_dtypes.bfloat16).astype(np.float32))
    xb = jnp.asarray(x, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(linears.round_to_dtype(xb, jnp.bfloat16), np.float32), np.asarray(xb, np.float32))


class ExpertActUpTest(unittest.TestCase):

  def _self(self, on, parts="all"):
    cfg = _cfg(
        on,
        parts,
        mlp_activation_round_per_op=True,
        activations_in_float32=False,
        decoder_block=ctypes.DecoderBlockType.LLAMA2,
        mlp_activations_limit=0.0,
    )
    return types.SimpleNamespace(config=cfg, dtype=jnp.bfloat16, activation_fn=jax.nn.silu)

  def _run(self, on, parts="all"):
    rng = np.random.default_rng(1)
    w0 = jnp.asarray(rng.standard_normal((16, 32)), jnp.bfloat16)
    w1 = jnp.asarray(rng.standard_normal((16, 32)), jnp.bfloat16)
    f = lambda a, b: moe.RoutedMoE.apply_ffn_activation(self._self(on, parts), a, b)  # pylint: disable=unnecessary-lambda-assignment
    return str(jax.make_jaxpr(f)(w0, w1)).count("reduce_precision"), np.asarray(jax.jit(f)(w0, w1), np.float32)

  def test_on_adds_one_rounding_value_unchanged(self):
    n_off, y_off = self._run(False)
    n_on, y_on = self._run(True)
    self.assertEqual(n_on, n_off + 1)
    np.testing.assert_array_equal(y_on, y_off)

  def test_parts_exclude(self):
    n_off, _ = self._run(False)
    n_other, _ = self._run(True, "attn_gate")
    self.assertEqual(n_other, n_off)


if __name__ == "__main__":
  unittest.main()
