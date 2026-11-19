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

"""Hy4 switches around the main/MTP split, all default off, on hy4-tiny (CPU).

- rope_bf16_gpu_form: YaRN RoPE (concatenated layout) in Megatron-Core's unfused bf16 form;
- hc_head_force_bf16_rounding: the hc_head stream collapse rounded to dtype with reduce_precision;
- plain_residual_force_bf16_rounding: plain (non hyper-connection) residual sums rounded the same way (the MTP layer);
- mtp_input_shared_final_norm: the MTP block takes the very decoder_norm output the head uses (one norm call);
- mtp_hc_head_param_stop_gradient: the MTP loss sends no gradient to the hc_head parameters;
- rmsnorm_cotangent_bf16_rounding: the RMSNorm (single_rounding) output goes through reduce_precision, so the cotangent
  entering the norm's backward is rounded to dtype.

Checks: explicit off equals default (bitwise); forward-only switches keep the forward bitwise; the rounding switches
change the numerics a little; the stop-gradient switch zeroes exactly the MTP part of the hc_head gradient.
"""

import sys
import types
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import ml_dtypes
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers import mhc
from maxtext.layers.embeddings import YarnRotaryEmbedding
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import deepseek
from maxtext.utils import maxtext_utils, model_creation_utils
from tests.utils.test_helpers import get_test_config_path

F32 = jnp.float32
SWITCHES = (
    "rope_bf16_gpu_form",
    "hc_head_force_bf16_rounding",
    "plain_residual_force_bf16_rounding",
    "mtp_input_shared_final_norm",
    "mtp_hc_head_param_stop_gradient",
    "rmsnorm_cotangent_bf16_rounding",
)


def _config(**kw):
  kw.setdefault("rmsnorm_single_rounding", True)
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      run_name="hy4_mtp_hc_diag_switches_test",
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
      mtp_input_post_final_norm=True,
      **kw,
  )


def _run(cfg, mtp_scale=1.0, main_scale=1.0):
  """Returns (main loss, MTP loss sum, flat grads) of main_scale·main + mtp_scale·Σ MTP losses on a fixed batch."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules):
    model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
  rng = np.random.default_rng(0)
  tokens = jnp.asarray(rng.integers(0, cfg.vocab_size, (1, cfg.max_target_length)), jnp.int32)
  pos = jnp.arange(cfg.max_target_length, dtype=jnp.int32)[None, :]
  seg = jnp.ones_like(tokens)

  def loss_fn(m):
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out = m(tokens, pos, decoder_segment_ids=seg, enable_dropout=False, model_mode="train",
              decoder_target_tokens=tokens, decoder_target_mask=seg)
    logits = out[0] if isinstance(out, tuple) else out
    logp = jax.nn.log_softmax(logits.astype(F32), axis=-1)
    main = -jnp.mean(jnp.take_along_axis(logp, tokens[..., None], axis=-1))
    mtp = jnp.sum(jnp.asarray(m.mtp_block.losses.get_value()))
    return main_scale * main + mtp_scale * mtp, (main, mtp)

  (_, (main, mtp)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
  flat = {"/".join(map(str, p)): np.asarray(v.get_value()) for p, v in nnx.to_flat_state(grads)}
  return float(main), float(mtp), flat


def _hc_head(flat):
  return {k: v for k, v in flat.items() if "hc_head" in k}


class ExplicitOffTest(unittest.TestCase):

  def test_explicit_off_equals_default(self):
    a = _run(_config())
    b = _run(_config(**{k: False for k in SWITCHES}))
    self.assertEqual(a[:2], b[:2])
    for k in a[2]:
      np.testing.assert_array_equal(a[2][k], b[2][k], err_msg=k)


class ForwardOnlySwitchesTest(unittest.TestCase):
  """mtp_input_shared_final_norm and mtp_hc_head_param_stop_gradient keep the forward values."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.base = _run(_config())

  def test_shared_final_norm_forward_unchanged(self):
    on = _run(_config(mtp_input_shared_final_norm=True))
    self.assertEqual(on[:2], self.base[:2])
    self.assertEqual(sorted(on[2]), sorted(self.base[2]))

  def test_stop_gradient_forward_unchanged_and_mtp_part_removed(self):
    on = _run(_config(mtp_hc_head_param_stop_gradient=True))
    self.assertEqual(on[:2], self.base[:2])
    # The MTP loss alone sends gradient to the hc_head parameters without the switch, none with it.
    mtp_only_off = _hc_head(_run(_config(), main_scale=0.0)[2])
    mtp_only_on = _hc_head(_run(_config(mtp_hc_head_param_stop_gradient=True), main_scale=0.0)[2])
    self.assertTrue(mtp_only_off)
    self.assertTrue(any(np.any(v != 0) for v in mtp_only_off.values()))
    for k, v in mtp_only_on.items():
      np.testing.assert_array_equal(v, np.zeros_like(v), err_msg=k)
    # The main loss alone gives the same hc_head gradient with or without the switch.
    main_off = _hc_head(_run(_config(), mtp_scale=0.0)[2])
    main_on = _hc_head(_run(_config(mtp_hc_head_param_stop_gradient=True), mtp_scale=0.0)[2])
    for k in main_off:
      np.testing.assert_array_equal(main_off[k], main_on[k], err_msg=k)


class RoundingSwitchesTest(unittest.TestCase):
  """hc_head / plain-residual / RMSNorm-cotangent rounding only pin, with reduce_precision, the bf16 rounding the code
  already asks for with astype. Run op by op (eager CPU) that rounding happens anyway, so the whole-model values stay the
  same; the switch shows up as reduce_precision ops in the traced program (under excess precision XLA may drop a plain
  convert round trip, never a reduce_precision). The RoPE form changes the values."""

  @staticmethod
  def _n_rp(fn, *args):
    return str(jax.make_jaxpr(fn)(*args)).count("reduce_precision")

  def test_whole_model(self):
    base = _run(_config())
    for name in ("hc_head_force_bf16_rounding", "plain_residual_force_bf16_rounding", "rmsnorm_cotangent_bf16_rounding"):
      on = _run(_config(**{name: True}))
      self.assertEqual(on[:2], base[:2], name)
    on = _run(_config(rope_bf16_gpu_form=True))
    self.assertTrue(np.isfinite(on[0]) and np.isfinite(on[1]))
    self.assertNotEqual(on[:2], base[:2])
    self.assertAlmostEqual(on[0], base[0], delta=1e-2 * abs(base[0]))
    self.assertAlmostEqual(on[1], base[1], delta=1e-2 * abs(base[1]))

  def test_hc_head_traced(self):
    counts = []
    for on in (False, True):
      cfg = _config(hc_head_force_bf16_rounding=on)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      head = mhc.DeepSeek4HyperHead(cfg, mesh, nnx.Rngs(0))
      x = jnp.asarray(np.random.default_rng(2).standard_normal((1, 8, cfg.mhc_expansion_rate, cfg.emb_dim)), jnp.bfloat16)
      counts.append(self._n_rp(lambda v, h=head: jax.grad(lambda u: h(u).astype(F32).sum())(v), x))
    self.assertGreater(counts[1], counts[0])

  def test_rmsnorm_traced(self):
    x = jnp.asarray(np.random.default_rng(3).standard_normal((2, 8, 32)), jnp.bfloat16)
    counts = []
    for on in (False, True):
      norm = RMSNorm(32, dtype=jnp.bfloat16, weight_dtype=F32, single_rounding=True, cotangent_bf16=on, rngs=nnx.Rngs(0))
      counts.append(self._n_rp(lambda v, n=norm: jax.grad(lambda u: n(u).astype(F32).sum())(v), x))
    self.assertGreater(counts[1], counts[0])

  def test_plain_residual_traced(self):
    v = jnp.ones((2, 8, 32), jnp.bfloat16)
    counts = []
    for on in (False, True):
      fake = types.SimpleNamespace(config=types.SimpleNamespace(plain_residual_force_bf16_rounding=on))
      counts.append(self._n_rp(lambda u, f=fake: deepseek.DeepSeekGenericLayer._round_plain_residual(f, u), v))
    self.assertEqual(counts[0], 0)
    self.assertGreater(counts[1], 0)


class RopeBf16GpuFormTest(unittest.TestCase):
  """rope_bf16_gpu_form equals t·cos + rotate_half(t)·sin with bf16 cos / sin, products and sums."""

  def test_matches_megatron_bf16_form(self):
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    kw = dict(embedding_dims=64, mesh=mesh, max_position_embeddings=256, original_max_position_embeddings=256,
              rope_theta=1e7, rope_factor=1.0, interleave=False, fprop_dtype=jnp.bfloat16)
    ref_rope = YarnRotaryEmbedding(**kw)
    gpu_rope = YarnRotaryEmbedding(**kw, bf16_gpu_form=True)
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((1, 128, 2, 64)), jnp.bfloat16)
    pos = jnp.arange(128, dtype=jnp.int32)[None, :]
    out = np.asarray(gpu_rope(x, pos).astype(F32))
    freqs = np.asarray(ref_rope.freqs_cis)[:128][None, :, None, :]
    bf = ml_dtypes.bfloat16

    def r(v):
      return np.asarray(v, np.float32).astype(bf).astype(np.float32)

    c, s = r(np.real(freqs)), r(np.imag(freqs))
    xf = np.asarray(x.astype(F32))
    x1, x2 = xf[..., :32], xf[..., 32:]
    want = np.concatenate([r(r(x1 * c) - r(x2 * s)), r(r(x2 * c) + r(x1 * s))], axis=-1)
    np.testing.assert_array_equal(out, want)
    # The default form differs only by rounding.
    ref = np.asarray(ref_rope(x, pos).astype(F32))
    self.assertFalse(np.array_equal(out, ref))
    np.testing.assert_allclose(out, ref, atol=0.05, rtol=0.02)


if __name__ == "__main__":
  unittest.main()
