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

"""hc_head_dgrad_force_bf16_rounding (default off): the final norm's output cotangent reaches the norm's backward as one
bf16 value (CPU).

- RMSNorm(output_cotangent_rounding=...): forward bitwise unchanged; the backward jaxpr gains one reduce_precision
  ("reduce_precision") or one optimization_barrier ("barrier"); the input gradient equals rounding the float32 cotangent
  to bf16 first; an unknown mode is rejected;
- whole model (hy4-tiny): off equals not setting the key; on (both modes) the main loss is bitwise unchanged and only
  the final norm is given the new argument.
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


def _norm(**kw):
  n = RMSNorm(64, epsilon=1e-5, dtype=jnp.bfloat16, weight_dtype=F32, single_rounding=True, rngs=nnx.Rngs(0), **kw)
  n.scale.set_value(jnp.asarray(1 + 0.05 * np.random.default_rng(1).standard_normal(64), F32))
  return n


class NormTest(unittest.TestCase):

  def setUp(self):
    rng = np.random.default_rng(0)
    self.x = jnp.asarray(rng.standard_normal((2, 8, 64)), jnp.bfloat16)
    self.ct = jnp.asarray(rng.standard_normal((2, 8, 64)), F32)  # a float32 cotangent, not on the bf16 grid

  def _vjp_x(self, norm, ct):
    """Input gradient for a float32 cotangent fed into the bf16 output (the transpose of the cast to float32)."""
    _, f = jax.vjp(lambda v: norm(v).astype(F32), self.x)
    return np.asarray(f(ct)[0], np.float32)

  def test_forward_unchanged(self):
    base = np.asarray(_norm()(self.x), np.float32)
    for mode in ("reduce_precision", "barrier"):
      np.testing.assert_array_equal(np.asarray(_norm(output_cotangent_rounding=mode)(self.x), np.float32), base)

  def test_backward_ops(self):
    def count(mode, op):
      n = _norm(output_cotangent_rounding=mode)
      return str(jax.make_jaxpr(lambda v, c: jax.vjp(lambda u: n(u).astype(F32), v)[1](c))(self.x, self.ct)).count(op)

    self.assertEqual(count("reduce_precision", "reduce_precision"), count("", "reduce_precision") + 1)
    self.assertEqual(count("barrier", "optimization_barrier"), 1)
    self.assertEqual(count("", "optimization_barrier"), 0)

  def test_gradient_is_bf16_cotangent(self):
    # The cotangent of the bf16 output is bf16 anyway; on CPU nothing elides the round trip, so both modes give the
    # same input gradient as the default, which equals feeding the bf16-rounded cotangent.
    ct_bf16 = jnp.asarray(np.asarray(self.ct).astype(ml_dtypes.bfloat16).astype(np.float32))
    want = self._vjp_x(_norm(), ct_bf16)
    for mode in ("", "reduce_precision", "barrier"):
      np.testing.assert_array_equal(self._vjp_x(_norm(output_cotangent_rounding=mode), self.ct), want, err_msg=mode)

  def test_unknown_mode(self):
    with self.assertRaises(ValueError):
      _norm(output_cotangent_rounding="truncate")


def _config(**kw):
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      run_name="hc_head_dgrad_force_bf16_rounding_test",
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
      rmsnorm_single_rounding=True,
      **kw,
  )


def _build(cfg):
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules):
    return model_creation_utils.from_config(cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))


def _run(cfg):
  """(main loss, flat grads) on a fixed batch."""
  model = _build(cfg)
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

  def test_off_equals_default(self):
    a, b = _run(_config()), _run(_config(hc_head_dgrad_force_bf16_rounding=False))
    self.assertEqual(a[0], b[0])
    for k in a[1]:
      np.testing.assert_array_equal(a[1][k], b[1][k], err_msg=k)

  def test_only_final_norm_gets_it(self):
    for mode in ("reduce_precision", "barrier"):
      model = _build(_config(hc_head_dgrad_force_bf16_rounding=True, hc_head_dgrad_force_bf16_rounding_mode=mode))
      norms = [m for _, m in nnx.iter_graph(model) if isinstance(m, RMSNorm)]
      self.assertGreater(len(norms), 1)
      self.assertEqual(model.decoder.decoder_norm.output_cotangent_rounding, mode)
      self.assertEqual([m for m in norms if m.output_cotangent_rounding], [model.decoder.decoder_norm])

  def test_on_loss_unchanged(self):
    base = _run(_config())
    for mode in ("reduce_precision", "barrier"):
      on = _run(_config(hc_head_dgrad_force_bf16_rounding=True, hc_head_dgrad_force_bf16_rounding_mode=mode))
      self.assertEqual(on[0], base[0], mode)


if __name__ == "__main__":
  unittest.main()
