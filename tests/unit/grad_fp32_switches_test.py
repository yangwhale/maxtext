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

"""rmsnorm_scale_grad_fp32 / logits_dense_wgrad_fp32 / embedding_grad_fp32 / qkv_proj_wgrad_fp32: forward unchanged,
gradient stays float32.

Without the switches, the gradients of these float32 parameters are first produced in the compute dtype (bf16) and only
then cast back to float32: the transpose of reduce_precision rounds the RMSNorm scale gradient, the bf16 kernel copy of
a DenseGeneral gets a bf16 weight gradient, and the bf16 embedding table copy gets a bf16 scatter-add.
"""

import re
import sys
import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from flax import nnx
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import embeddings, linears
from maxtext.layers.attentions import Attention
from maxtext.layers.normalizations import RMSNorm
from maxtext.utils import max_utils, maxtext_utils
from tests.utils.test_helpers import get_test_config_path

BF16 = ml_dtypes.bfloat16


def _bf16_representable(a):
  a = np.asarray(a, np.float32)
  return np.array_equal(a, a.astype(BF16).astype(np.float32))


class RoundToDtypeStraightThroughTest(unittest.TestCase):

  def test_forward_rounds_gradient_passes_through(self):
    x = jnp.asarray([1.0 + 2.0**-12, 3.0, -0.3], jnp.float32)
    w = jnp.asarray([1.00001, 2.0, 3.0], jnp.float32)
    y = max_utils.round_to_dtype_straight_through(x, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x.astype(jnp.bfloat16).astype(jnp.float32)))
    g = jax.grad(lambda v: jnp.sum(max_utils.round_to_dtype_straight_through(v, jnp.bfloat16) * w))(x)
    np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
    # plain reduce_precision rounds the cotangent too
    g0 = jax.grad(lambda v: jnp.sum(jax.lax.reduce_precision(v, 8, 7) * w))(x)
    self.assertFalse(np.array_equal(np.asarray(g0), np.asarray(w)))


class RmsNormScaleGradFp32Test(unittest.TestCase):
  D = 256

  def _grad(self, flag):
    """Forward output, scale gradient, and its float64 reference (bf16 cotangent, exact sum over tokens)."""
    rng = np.random.default_rng(0)
    x = jnp.asarray((rng.standard_normal((512, self.D)) * 3).astype(BF16))
    w = jnp.asarray(rng.standard_normal((512, self.D)).astype(np.float32))
    n = RMSNorm(
        self.D,
        epsilon=1e-5,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.float32,
        single_rounding=True,
        scale_grad_fp32=flag,
        rngs=nnx.Rngs(params=0),
    )
    n.scale.value = jnp.asarray((1 + 0.1 * rng.standard_normal(self.D)).astype(np.float32))

    def loss(m):
      return jnp.sum(m(x).astype(jnp.float32) * w)

    y = np.asarray(n(x).astype(jnp.float32))
    g = nnx.grad(loss)(n).scale.value
    x64 = np.asarray(x.astype(jnp.float32), np.float64)
    normed = x64 / np.sqrt(np.mean(x64 * x64, -1, keepdims=True) + 1e-5)
    ref = np.sum(normed * np.asarray(w.astype(jnp.bfloat16).astype(jnp.float32), np.float64), 0)  # bf16 cotangent
    return y, np.asarray(g, np.float32), ref

  def test_forward_unchanged_and_scale_grad_fp32(self):
    y0, g0, ref = self._grad(False)
    y1, g1, _ = self._grad(True)
    np.testing.assert_array_equal(y0, y1)
    self.assertTrue(_bf16_representable(g0))  # default: the scale gradient was rounded to bf16
    self.assertFalse(_bf16_representable(g1))
    e0 = np.linalg.norm(g0 - ref) / np.linalg.norm(ref)
    e1 = np.linalg.norm(g1 - ref) / np.linalg.norm(ref)
    self.assertLess(e1, 1e-5)
    self.assertGreater(e0, 20 * e1)


class DenseKernelGradFp32Test(unittest.TestCase):

  def _run(self, flag):
    """Forward output, kernel gradient, and its float64 reference."""
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((2, 64, 128)).astype(BF16))
    w = jnp.asarray(rng.standard_normal((2, 64, 48)).astype(np.float32))
    layer = linears.DenseGeneral(
        in_features_shape=128,
        out_features_shape=48,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.float32,
        kernel_grad_fp32=flag,
        rngs=nnx.Rngs(params=0),
    )
    layer.kernel.value = jnp.asarray(rng.standard_normal((128, 48)).astype(np.float32))

    def loss(m):
      return jnp.sum(m(x).astype(jnp.float32) * w)

    out = np.asarray(layer(x).astype(jnp.float32))
    g = np.asarray(nnx.grad(loss)(layer).kernel.value, np.float32)
    ct = np.asarray(w.astype(jnp.bfloat16).astype(jnp.float32), np.float64).reshape(-1, 48)
    ref = np.asarray(x.astype(jnp.float32), np.float64).reshape(-1, 128).T @ ct
    return out, g, ref

  def test_forward_unchanged_and_kernel_grad_fp32(self):
    o0, g0, ref = self._run(False)
    o1, g1, _ = self._run(True)
    self.assertLess(np.mean(o0 != o1), 0.01)  # float32 summation order can flip a rare rounding tie
    self.assertTrue(_bf16_representable(g0))  # default: wgrad produced in bf16
    self.assertFalse(_bf16_representable(g1))
    e0 = np.linalg.norm(g0 - ref) / np.linalg.norm(ref)
    e1 = np.linalg.norm(g1 - ref) / np.linalg.norm(ref)
    self.assertLess(e1, 1e-5)
    self.assertGreater(e0, 20 * e1)


class EmbeddingGradFp32Test(unittest.TestCase):

  def _cfg(self, flag):
    argv = [sys.argv[0], get_test_config_path()]
    return pyconfig.initialize(
        argv,
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
        max_target_length=128,
        embedding_grad_fp32=flag,
    )

  def _run(self, flag):
    """Forward output, table gradient, and its float64 reference (exact scatter-add of bf16 cotangents)."""
    cfg = self._cfg(flag)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    layer = embeddings.Embed(
        num_embeddings=16, num_features=32, config=cfg, mesh=mesh, dtype=jnp.bfloat16, rngs=nnx.Rngs(params=0)
    )
    rng = np.random.default_rng(2)
    layer.embedding.value = jnp.asarray(rng.standard_normal((16, 32)).astype(np.float32))
    ids = jnp.asarray(rng.integers(0, 4, (4, 128)), jnp.int32)  # few ids: many tokens per row
    w = jnp.asarray(rng.standard_normal((4, 128, 32)).astype(np.float32))

    def loss(m):
      return jnp.sum(m(ids).astype(jnp.float32) * w)

    out = np.asarray(layer(ids).astype(jnp.float32))
    g = np.asarray(nnx.grad(loss)(layer).embedding.value, np.float32)
    ct = np.asarray(w.astype(jnp.bfloat16).astype(jnp.float32), np.float64).reshape(-1, 32)
    ref = np.zeros((16, 32))
    np.add.at(ref, np.asarray(ids).reshape(-1), ct)
    return out, g, ref

  def test_forward_unchanged_and_table_grad_fp32(self):
    o0, g0, ref = self._run(False)
    o1, g1, _ = self._run(True)
    np.testing.assert_array_equal(o0, o1)
    e0 = np.linalg.norm(g0 - ref) / np.linalg.norm(ref)
    e1 = np.linalg.norm(g1 - ref) / np.linalg.norm(ref)
    self.assertLess(e1, 1e-6)
    self.assertGreater(e0, 20 * e1)


class QkvProjWgradFp32Test(unittest.TestCase):
  """qkv_proj_wgrad_fp32 reaches the q/k/v projections (separate or fused) and nothing else."""

  def _cfg(self, flag, fused_qkv=False):
    argv = [sys.argv[0], get_test_config_path()]
    return pyconfig.initialize(
        argv,
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
        max_target_length=64,
        base_emb_dim=128,
        base_num_query_heads=4,
        base_num_kv_heads=4 if fused_qkv else 2,
        head_dim=32,
        dtype="bfloat16",
        weight_dtype="float32",
        attention="dot_product",
        fused_qkv=fused_qkv,
        qkv_proj_wgrad_fp32=flag,
    )

  def _attn(self, flag, fused_qkv=False):
    cfg = self._cfg(flag, fused_qkv)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    shape = (int(cfg.global_batch_size_to_train_on), cfg.max_target_length, cfg.emb_dim)
    attn = Attention(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        inputs_q_shape=shape,
        inputs_kv_shape=shape,
        mesh=mesh,
        attention_kernel="dot_product",
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    return attn, shape

  def test_switch_reaches_qkv_projections_only(self):
    for flag in (False, True):
      attn, _ = self._attn(flag)
      for name in ("query", "key", "value"):
        self.assertEqual(getattr(attn, name).kernel_grad_fp32, flag, name)
      self.assertFalse(attn.out.kernel_grad_fp32)
      fused, _ = self._attn(flag, fused_qkv=True)
      self.assertEqual(fused.qkv_proj.kernel_grad_fp32, flag)
      self.assertFalse(fused.out.kernel_grad_fp32)

  def _run(self, flag):
    """Attention output and the four projection kernel gradients, same weights and inputs for both settings."""
    attn, shape = self._attn(flag)
    rng = np.random.default_rng(3)
    x = jnp.asarray((rng.standard_normal(shape)).astype(BF16))
    w = jnp.asarray(rng.standard_normal(shape).astype(np.float32))
    pos = jnp.broadcast_to(jnp.arange(shape[1], dtype=jnp.int32), shape[:2])
    seg = jnp.ones(shape[:2], jnp.int32)

    def fwd(m):
      out, _ = m(x, x, inputs_positions=pos, decoder_segment_ids=seg, deterministic=True, model_mode=MODEL_MODE_TRAIN)
      return out

    def loss(m):
      return jnp.sum(fwd(m).astype(jnp.float32) * w)

    out = np.asarray(fwd(attn).astype(jnp.float32))
    g = nnx.grad(loss)(attn)
    grads = {name: np.asarray(getattr(g, name).kernel.value, np.float32) for name in ("query", "key", "value", "out")}
    return out, grads

  def test_forward_unchanged_and_qkv_wgrad_fp32(self):
    o0, g0 = self._run(False)
    o1, g1 = self._run(True)
    self.assertLess(np.mean(o0 != o1), 0.01)  # float32 summation order can flip a rare rounding tie
    for name in ("query", "key", "value"):
      self.assertTrue(_bf16_representable(g0[name]), name)  # default: wgrad produced in bf16
      self.assertFalse(_bf16_representable(g1[name]), name)
      rel = np.linalg.norm(g1[name] - g0[name]) / np.linalg.norm(g0[name])
      self.assertLess(rel, 2e-2, name)  # same gradient up to bf16 rounding
    self.assertTrue(_bf16_representable(g0["out"]))  # the output projection is not touched
    self.assertTrue(_bf16_representable(g1["out"]))


def _all_reduce_operands(hlo_text):
  """(dtype, shape) of every array an all-reduce in the optimized HLO produces (tuple elements counted one by one)."""
  found = []
  for line in hlo_text.splitlines():
    m = re.search(r" = (.*?) all-reduce(?:-start)?\(", line)
    if m:
      found += re.findall(r"(bf16|f32|s32|u32|pred)\[([\d,]*)\]", m.group(1))
  return found


@pytest.mark.tpu_backend
class QkvProjWgradFp32UspCompileTest(unittest.TestCase):
  """Under USP the q/k/v kernel gradients are all-reduced across devices: in bf16 by default, in f32 with the switch.

  Compiled ahead of time on CPU for a v5p-16 topology (8 devices: fsdp 2 x ring 2 x Ulysses 2, the layout of the
  Hy3 USP runs); no TPU needed. With fsdp 1 the q/k/v kernel gradients take another path and this check sees nothing.
  """

  EMB, HEADS, KV_HEADS, HEAD_DIM = 256, 4, 2, 128

  def _all_reduces(self, flag):
    # pylint: disable=import-outside-toplevel
    from maxtext.trainers.pre_train import train, train_compile
    from maxtext.utils import sharding, train_utils

    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="qkv_wgrad_usp",
        base_output_directory="/tmp/qkv_wgrad_usp",
        enable_checkpointing=False,
        compile_topology="v5p-16",
        compile_topology_num_slices=1,
        steps=2,
        per_device_batch_size=1.0,
        max_target_length=1024,
        base_emb_dim=self.EMB,
        base_mlp_dim=512,
        base_num_decoder_layers=1,
        base_num_query_heads=self.HEADS,
        base_num_kv_heads=self.KV_HEADS,
        head_dim=self.HEAD_DIM,
        vocab_size=1024,
        dtype="bfloat16",
        weight_dtype="float32",
        attention="flash",
        use_tokamax_splash=True,
        ici_fsdp_parallelism=2,
        ici_context_parallelism=2,
        ici_context_usp_ulysses_parallelism=2,
        context_parallel_strategy="usp",
        qkv_proj_wgrad_fp32=flag,
    )
    mesh = train_compile.get_topology_mesh(config)
    shaped_args, _, state_mesh_shardings, _, graphdef = train_compile.get_shaped_inputs(mesh, config)
    params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)
    p_train, _ = train_utils.jit_train_and_eval_step(
        config, graphdef, mesh, shaped_args[0], state_mesh_shardings, train.train_step, params_shardings=params_shardings
    )
    with jax.set_mesh(mesh), train.logical_axis_rules(config.logical_axis_rules):
      compiled = p_train.lower(shaped_args[0], shaped_args[1]).compile()
    return _all_reduce_operands(compiled.as_text())

  def test_qkv_kernel_grad_all_reduce_dtype(self):
    q = ",".join(map(str, (self.EMB, self.HEADS, self.HEAD_DIM)))
    kv = ",".join(map(str, (self.EMB, self.KV_HEADS, self.HEAD_DIM)))
    off, on = self._all_reduces(False), self._all_reduces(True)
    for shape in (q, kv):
      self.assertIn(("bf16", shape), off, shape)  # default: summed across devices in bf16
      self.assertNotIn(("bf16", shape), on, shape)
      self.assertIn(("f32", shape), on, shape)


if __name__ == "__main__":
  unittest.main()
