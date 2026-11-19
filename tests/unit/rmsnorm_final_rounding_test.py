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

"""rmsnorm_final_rounding (diagnostic, default ""): how the final norm (decoder_norm) rounds, on hy4-tiny (CPU).

- RMSNorm(strict_double_rounding=True) equals bf16(bf16(normalized) * bf16(scale)) bitwise, with reduce_precision in
  the jaxpr (so the compiler cannot drop the roundings as excess precision);
- whole model: explicit "" equals not setting the key; "single" on top of rmsnorm_single_rounding=True is the same
  model bitwise; "double_strict" only touches the final norm (at init its scale is exactly 1, so the forward is unchanged
  and only that norm's scale gradient moves).
"""

import sys
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import ml_dtypes
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers.normalizations import RMSNorm
from maxtext.utils import maxtext_utils, model_creation_utils
from tests.utils.test_helpers import get_test_config_path

F32 = jnp.float32


def _bf16(a):
  return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


class StrictDoubleRoundingTest(unittest.TestCase):

  def _norm(self, **kw):
    n = RMSNorm(64, epsilon=1e-5, dtype=jnp.bfloat16, weight_dtype=F32, rngs=nnx.Rngs(0), **kw)
    n.scale.set_value(jnp.asarray(1 + 0.05 * np.random.default_rng(1).standard_normal(64), F32))
    return n

  def test_matches_two_roundings(self):
    x = jnp.asarray(np.random.default_rng(0).standard_normal((2, 8, 64)), jnp.bfloat16)
    norm = self._norm(strict_double_rounding=True)
    xf = np.asarray(x, np.float32)
    normalized = xf * np.asarray(jax.lax.rsqrt(jnp.mean(jnp.square(jnp.asarray(xf)), -1, keepdims=True) + 1e-5))
    want = _bf16(_bf16(normalized) * _bf16(norm.scale.get_value()))
    np.testing.assert_array_equal(np.asarray(norm(x), np.float32), want)

  def test_roundings_are_reduce_precision(self):
    x = jnp.zeros((1, 4, 64), jnp.bfloat16)
    strict = self._norm(strict_double_rounding=True)
    default = self._norm()
    count = lambda m: str(jax.make_jaxpr(lambda v: m(v))(x)).count("reduce_precision")
    self.assertEqual(count(strict), 3)  # normalized value, scale, product
    self.assertEqual(count(default), 0)


def _config(**kw):
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      run_name="rmsnorm_final_rounding_test",
      enable_checkpointing=False,
      log_config=False,
      skip_jax_distributed_system=True,
      model_name="hy4-tiny",
      per_device_batch_size=1,
      max_target_length=32,
      max_prefill_predict_length=32,
      dtype="bfloat16",
      weight_dtype="float32",
      attention="dot_product",
      sparse_matmul=False,
      megablox=False,
      **kw,
  )


def _run(cfg):
  """(main loss, flat grads) on a fixed batch."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules):
    model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
  tokens = jnp.asarray(np.random.default_rng(0).integers(0, cfg.vocab_size, (1, cfg.max_target_length)), jnp.int32)
  pos = jnp.arange(cfg.max_target_length, dtype=jnp.int32)[None, :]
  seg = jnp.ones_like(tokens)

  def loss_fn(m):
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out = m(tokens, pos, decoder_segment_ids=seg, enable_dropout=False, model_mode="train",
              decoder_target_tokens=tokens, decoder_target_mask=seg)
    logits = out[0] if isinstance(out, tuple) else out
    logp = jax.nn.log_softmax(logits.astype(F32), axis=-1)
    return -jnp.mean(jnp.take_along_axis(logp, tokens[..., None], axis=-1))

  loss, grads = nnx.value_and_grad(loss_fn)(model)
  return float(loss), {"/".join(map(str, p)): np.asarray(v.get_value()) for p, v in nnx.to_flat_state(grads)}


class ModelTest(unittest.TestCase):

  def _assert_same(self, a, b):
    self.assertEqual(a[0], b[0])
    for k in a[1]:
      np.testing.assert_array_equal(a[1][k], b[1][k], err_msg=k)

  def test_explicit_empty_equals_default(self):
    self._assert_same(_run(_config(rmsnorm_single_rounding=False)),
                      _run(_config(rmsnorm_single_rounding=False, rmsnorm_final_rounding="")))

  def test_single_on_single_rounding_is_unchanged(self):
    self._assert_same(_run(_config(rmsnorm_single_rounding=True)),
                      _run(_config(rmsnorm_single_rounding=True, rmsnorm_final_rounding="single")))

  def test_double_strict_only_touches_final_norm(self):
    # At init the scale is exactly 1, so the second rounding (normalized value times the scale) is exact: the forward is
    # unchanged, and of all gradients only the final norm's own scale gradient changes (its cotangent is now rounded).
    base = _run(_config(rmsnorm_single_rounding=True))
    on = _run(_config(rmsnorm_single_rounding=True, rmsnorm_final_rounding="double_strict"))
    self.assertEqual(on[0], base[0])
    changed = [k for k in base[1] if not np.array_equal(base[1][k], on[1][k])]
    self.assertEqual(changed, ["decoder/decoder_norm/scale"])


if __name__ == "__main__":
  unittest.main()
