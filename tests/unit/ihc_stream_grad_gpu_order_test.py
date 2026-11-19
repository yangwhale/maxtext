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

"""ihc_stream_grad_gpu_order: the streams' cotangent is summed per use in bf16, in Megatron-Core's autograd order."""

import types
import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from flax import nnx

from maxtext.layers import mhc

S, B, K, D = 16, 2, 4, 64


def _cfg(on):
  return types.SimpleNamespace(
      mhc_expansion_rate=K,
      dtype=jnp.bfloat16,
      weight_dtype=jnp.float32,
      normalization_layer_epsilon=1e-6,
      hc_eps=1e-6,
      hc_post_magnitude=2.0,
      hc_matmul_precision="highest",
      hc_init_std=0.02,
      ihc_stream_sum_unrolled=True,
      ihc_force_bf16_rounding=True,
      ihc_stream_grad_gpu_order=on,
      transcendental_accuracy_highest=False,
      use_ihc_pallas_kernel=False,
      hc_head_norm_epsilon=1e-6,
      hc_head_base_init=-1.0986,
      emb_dim=D,
      hc_head_force_bf16_rounding=False,
  )


def _inputs(seed=0):
  rng = np.random.default_rng(seed)
  x = jnp.asarray(rng.standard_normal((B, S, K, D)), jnp.bfloat16)
  w = jnp.asarray(rng.standard_normal((D,)), jnp.bfloat16)
  g = jnp.asarray(rng.standard_normal((B, S, K, D)), jnp.float32)
  return x, w, g


def _ihc(on):
  m = mhc.IdentityHyperConnections(_cfg(on), D, None, nnx.Rngs(0))
  rng = np.random.default_rng(1)
  m.pre_alpha[...] = jnp.asarray(rng.standard_normal((K * D, K)) * 0.05, jnp.float32)
  m.post_alpha[...] = jnp.asarray(rng.standard_normal((K * D, K)) * 0.05, jnp.float32)
  m.pre_beta[...] = jnp.asarray(rng.standard_normal((K,)) * 0.1, jnp.float32)
  m.post_beta[...] = jnp.asarray(rng.standard_normal((K,)) * 0.1, jnp.float32)
  m.pre_alpha_scale[...] = jnp.asarray([0.5], jnp.float32)
  m.post_alpha_scale[...] = jnp.asarray([0.7], jnp.float32)
  return m


def _ihc_loss(m, x, w, g):
  out, _ = m._xla_call(lambda v: v, lambda inputs, **_: inputs * w, x, mhc.HyperConnectionType.MLP_DENSE)
  return jnp.sum(out.astype(jnp.float32) * g)


def _r(v):
  return np.asarray(v, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


class FanoutTest(unittest.TestCase):

  def test_forward_is_copies(self):
    x, _, _ = _inputs()
    for c in mhc.stream_fanout(x, 3):
      np.testing.assert_array_equal(np.asarray(c), np.asarray(x))

  def test_backward_adds_in_bf16_in_index_order(self):
    rng = np.random.default_rng(2)
    x = jnp.zeros((64, 64), jnp.bfloat16)
    cts = [jnp.asarray(rng.standard_normal((64, 64)) * 10.0 ** e, jnp.float32) for e in (0, -2, 1)]

    def f(x):
      a, b, c = mhc.stream_fanout(x, 3)
      return sum(jnp.sum(t.astype(jnp.float32) * ct) for t, ct in zip((a, b, c), cts))

    got = np.asarray(jax.jit(jax.grad(f))(x), np.float32)
    # each cotangent reaches the copy as bf16 (transpose of the cast); then acc = r(r(c0) + r(c1)); r(acc + r(c2))
    c0, c1, c2 = (_r(c) for c in cts)
    want = _r(_r(c0 + c1) + c2)
    np.testing.assert_array_equal(got, want)


class IhcStreamGradTest(unittest.TestCase):

  def test_forward_unchanged(self):
    # eager on CPU the branch output is already bf16, so the switch does not change the forward values
    x, w, g = _inputs()
    a = _ihc_loss(_ihc(False), x, w, g)
    b = _ihc_loss(_ihc(True), x, w, g)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_param_grads_of_the_block_unchanged(self):
    # the switch only changes how the three stream cotangents are summed into dx; the gate parameters' grads do not
    # depend on it inside a single block
    x, w, g = _inputs()
    grads = []
    for on in (False, True):
      m = _ihc(on)
      gd, params, rest = nnx.split(m, nnx.Param, ...)
      grads.append(jax.grad(lambda p, gd=gd, rest=rest: _ihc_loss(nnx.merge(gd, p, rest), x, w, g))(params))
    for a, b in zip(jax.tree.leaves(grads[0]), jax.tree.leaves(grads[1])):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_stream_grad_matches_megatron_autograd(self):
    try:
      import torch  # pylint: disable=import-outside-toplevel
      import torch.nn.functional as F  # pylint: disable=import-outside-toplevel
    except ImportError:
      self.skipTest("torch not installed")
    x, w, g = _inputs()
    m = _ihc(True)
    alpha, pre_s, post_s, pre_b, post_b = (np.asarray(t) for t in m._gate_params())
    # Megatron-Core (hy4_mcore Hy4HyperConnection + hc_residual) on the same values, autograd in bf16 / float32
    xt = torch.tensor(np.asarray(x, np.float32)).to(torch.bfloat16).reshape(B, S, K * D).requires_grad_(True)
    # creation order as in Hy4TransformerLayer.forward (the residual view first): it fixes the order in which autograd
    # adds the three bf16 gradients (weighted-sum path + gate path first, then the residual)
    residual = xt.view(B, S, K, D)
    flat = xt.float()
    fn = torch.tensor(alpha.T)
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
    pre_l, post_l = mixes.split(K, dim=-1)
    pre = torch.sigmoid(pre_l * float(pre_s[0]) + torch.tensor(pre_b)) + 1e-6
    post = 2.0 * torch.sigmoid(post_l * float(post_s[0]) + torch.tensor(post_b)) + 1e-6
    li = torch.sum(pre.unsqueeze(-1) * xt.view(B, S, K, D), dim=2).to(torch.bfloat16)
    lo = li * torch.tensor(np.asarray(w, np.float32)).to(torch.bfloat16)
    h = (post.float().unsqueeze(-1) * lo.float().unsqueeze(-2) + residual.float()).to(torch.bfloat16)
    (h.float() * torch.tensor(np.asarray(g))).sum().backward()
    gpu = xt.grad.float().reshape(B, S, K, D).numpy()
    match = {}
    for on in (False, True):
      mm = _ihc(on)
      dx = np.asarray(jax.jit(jax.grad(lambda v, mm=mm: _ihc_loss(mm, v, w, g)))(x), np.float32)
      match[on] = float(np.mean(dx == gpu))
    # float32 matmul / reduction orders differ between torch and XLA, so not every element is bitwise equal;
    # with the switch the bf16 rounding sequence is the GPU's and nearly all are
    self.assertGreater(match[True], 0.999)
    self.assertGreater(match[True], match[False])


class HcHeadStreamGradTest(unittest.TestCase):

  def _head(self, on):
    h = mhc.DeepSeek4HyperHead(_cfg(on), None, nnx.Rngs(0))
    rng = np.random.default_rng(3)
    h.hc_fn[...] = jnp.asarray(rng.standard_normal((K * D, K)) * 0.05, jnp.float32)
    return h

  def test_forward_unchanged_and_grad_rounding_order(self):
    x, _, _ = _inputs()
    g = jnp.asarray(np.random.default_rng(4).standard_normal((B, S, D)), jnp.float32)
    outs, dxs = [], []
    for on in (False, True):
      h = self._head(on)
      outs.append(np.asarray(h(x), np.float32))
      dxs.append(np.asarray(jax.grad(lambda v, h=h: jnp.sum(h(v).astype(jnp.float32) * g))(x), np.float32))
    np.testing.assert_array_equal(outs[0], outs[1])
    self.assertTrue(np.all(dxs[1] == _r(dxs[1])))  # bf16 values


if __name__ == "__main__":
  unittest.main()


class PartsTest(unittest.TestCase):
  """ihc_stream_grad_gpu_order_parts picks the cotangent summation, the branch-output rounding, or both."""

  def _dx(self, parts):
    x, w, g = _inputs()
    m = _ihc(True)
    m.config.ihc_stream_grad_gpu_order_parts = parts
    return np.asarray(jax.jit(jax.grad(lambda v: _ihc_loss(m, v, w, g)))(x), np.float32)

  def test_all_is_the_default(self):
    x, w, g = _inputs()
    m = _ihc(True)  # no parts attribute: defaults to "all"
    want = np.asarray(jax.jit(jax.grad(lambda v: _ihc_loss(m, v, w, g)))(x), np.float32)
    np.testing.assert_array_equal(self._dx("all"), want)

  def test_each_part_alone_differs_from_both(self):
    both = self._dx("all")
    self.assertFalse(np.array_equal(self._dx("stream"), both))
    self.assertFalse(np.array_equal(self._dx("branch"), both))


class CDiagSwitchesTest(unittest.TestCase):
  """hc_head_force_bf16_rounding_forward_only and ihc_stream_grad_gpu_order_skip_hc_head (diagnostics, default off)."""

  def _head(self, on, **kw):
    cfg = _cfg(on)
    for k, v in kw.items():
      setattr(cfg, k, v)
    h = mhc.DeepSeek4HyperHead(cfg, None, nnx.Rngs(0))
    rng = np.random.default_rng(3)
    h.hc_fn[...] = jnp.asarray(rng.standard_normal((K * D, K)) * 0.05, jnp.float32)
    return h

  def _n_rp(self, h):
    """reduce_precision ops in the jaxpr of the input gradient (the switches act on rounding XLA may otherwise elide;
    on CPU without excess precision the values can coincide, so the graph is compared)."""
    x, _, _ = _inputs()
    g = jnp.asarray(np.random.default_rng(4).standard_normal((B, S, D)), jnp.float32)
    jx = jax.make_jaxpr(jax.grad(lambda v: jnp.sum(h(v).astype(jnp.float32) * g)))(x)
    return str(jx).count("reduce_precision")

  def _run(self, h):
    x, _, _ = _inputs()
    g = jnp.asarray(np.random.default_rng(4).standard_normal((B, S, D)), jnp.float32)
    out = np.asarray(h(x), np.float32)
    dx = np.asarray(jax.grad(lambda v: jnp.sum(h(v).astype(jnp.float32) * g))(x), np.float32)
    return out, dx

  def test_round_forward_only_value_and_identity_cotangent(self):
    v = jnp.asarray(np.random.default_rng(5).standard_normal((64,)), jnp.float32)
    np.testing.assert_array_equal(np.asarray(mhc.round_forward_only(v, jnp.bfloat16)), _r(np.asarray(v)))
    ct = jnp.asarray(np.random.default_rng(6).standard_normal((64,)), jnp.float32)
    _, vjp = jax.vjp(lambda u: mhc.round_forward_only(u, jnp.bfloat16), v)
    np.testing.assert_array_equal(np.asarray(vjp(ct)[0]), np.asarray(ct))

  def test_forward_only_keeps_forward_changes_cotangent(self):
    o_full, d_full = self._run(self._head(False, hc_head_force_bf16_rounding=True))
    o_fwd, d_fwd = self._run(
        self._head(False, hc_head_force_bf16_rounding=True, hc_head_force_bf16_rounding_forward_only=True)
    )
    np.testing.assert_array_equal(o_full, o_fwd)
    np.testing.assert_array_equal(d_full, d_fwd)  # equal here: the head output's own bf16 cast rounds the cotangent
    n_full = self._n_rp(self._head(False, hc_head_force_bf16_rounding=True))
    n_fwd = self._n_rp(self._head(False, hc_head_force_bf16_rounding=True, hc_head_force_bf16_rounding_forward_only=True))
    self.assertEqual(n_full - n_fwd, 1)  # the transpose's reduce_precision is gone

  def test_forward_only_is_inert_without_m52(self):
    o0, d0 = self._run(self._head(False))
    o1, d1 = self._run(self._head(False, hc_head_force_bf16_rounding_forward_only=True))
    np.testing.assert_array_equal(o0, o1)
    np.testing.assert_array_equal(d0, d1)

  def test_skip_hc_head_restores_the_plain_head(self):
    o_off, d_off = self._run(self._head(False))
    o_skip, d_skip = self._run(self._head(True, ihc_stream_grad_gpu_order_skip_hc_head=True))
    np.testing.assert_array_equal(o_off, o_skip)
    np.testing.assert_array_equal(d_off, d_skip)
    self.assertGreater(
        self._n_rp(self._head(True)), self._n_rp(self._head(True, ihc_stream_grad_gpu_order_skip_hc_head=True))
    )
