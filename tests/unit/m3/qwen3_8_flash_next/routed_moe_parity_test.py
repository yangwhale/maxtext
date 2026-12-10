# Copyright 2026 Google LLC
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

"""qwen_moe_routed_impl parity: Qwen3.8 MoE block on RoutedMoE.sparse_matmul vs the m3 executor.

Runs on 8 host CPU devices (float32): forward and gradients (input, router, shared expert, expert weights) of the
routed path against the unsharded m3 ragged_dot reference, for EP=1 (fsdp=8) and EP=4 (fsdp=2) with
use_ring_of_experts, plain and with use_ragged_sort + ragged_buffer_factor. EP > 1 without the ring needs
ragged-all-to-all, which XLA:CPU does not implement. Standalone: `python3 routed_moe_parity_test.py [1:plain 4:ring ...]`.
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys  # pylint: disable=wrong-import-position

from flax import nnx  # pylint: disable=wrong-import-position
import jax  # pylint: disable=wrong-import-position
import jax.numpy as jnp  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position

from maxtext.configs import pyconfig  # pylint: disable=wrong-import-position,no-name-in-module
from maxtext.m3.core import moe as m3_moe  # pylint: disable=wrong-import-position
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as qm  # pylint: disable=wrong-import-position
from maxtext.utils import globals as maxtext_globals  # pylint: disable=wrong-import-position
from maxtext.utils import maxtext_utils  # pylint: disable=wrong-import-position

E, K, H, I, B, S = 16, 4, 256, 64, 8, 32


CASES = {
    "plain": {},
    "ring": {"use_ring_of_experts": True},
    "ringrs": {"use_ring_of_experts": True, "use_ragged_sort": True, "ragged_buffer_factor": 4.0},
}


def _config(ep: int, variant: str):
  return pyconfig.initialize(
      [None, f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"],
      model_name="qwen3.8-flash-next-mini",
      override_model_config=True,
      run_name="routed_parity",
      enable_checkpointing=False,
      megablox=False,
      use_tokamax_gmm=False,
      use_gmm_v2=False,
      dtype="float32",
      weight_dtype="float32",
      matmul_precision="highest",
      packing=False,
      scan_layers=False,
      num_experts=E,
      num_experts_per_tok=K,
      per_device_batch_size=1,
      max_target_length=S,
      ici_fsdp_parallelism=-1,
      ici_expert_parallelism=ep,
      qwen_moe_routed_impl=True,
      **CASES[variant],
  )


def _block(cfg, routed: bool):
  kw = {
      "emb_dim": H,
      "moe_mlp_dim": I,
      "num_experts": E,
      "num_experts_per_tok": K,
      "norm_topk_prob": True,
      "routed_scaling_factor": 1.0,
      "dtype": jnp.float32,
      "weight_dtype": jnp.float32,
      "shared_expert_intermediate_size": I,
      "rngs": nnx.Rngs(params=0),
  }
  if routed:
    return qm.Qwen3_8SparseMoeBlock(routed_impl_config=cfg, **kw)
  return qm.Qwen3_8SparseMoeBlock(executor=m3_moe.RAGGED_DOT, gate_up_3d=True, **kw)


def _rel(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def run_case(ep: int, variant: str) -> float:
  """Returns the worst relative L2 error over the output and all gradients."""
  cfg = _config(ep, variant)
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  ref = _block(cfg, routed=False)
  with qm.routed_moe_mesh(mesh):
    new = _block(cfg, routed=True)
  # Same weights: router, shared expert, shared gate copied; experts split [gate | up].
  new.gate.linear.kernel[...] = ref.gate.linear.kernel[...]
  for name in ("gate_proj", "up_proj", "down_proj"):
    getattr(new.shared_expert, name).kernel[...] = getattr(ref.shared_expert, name).kernel[...]
  new.shared_expert_gate.kernel[...] = ref.shared_expert_gate.kernel[...]
  gu = ref.experts.gate_up_proj[...]
  new.experts.routed.wi_0[...] = gu[..., :I]
  new.experts.routed.wi_1[...] = gu[..., I:]
  new.experts.routed.wo[...] = ref.experts.down_proj[...]

  kx, kc = jax.random.split(jax.random.key(1))
  x = jax.random.normal(kx, (B, S, H), jnp.float32)
  ct = jax.random.normal(kc, (B, S, H), jnp.float32)

  def loss(model, x_in):
    return jnp.sum(model(x_in) * ct)

  def fwd_grad(model, x_in):
    out = model(x_in)
    (gm, gx) = nnx.grad(loss, argnums=(0, 1))(model, x_in)
    return out, gm, gx

  out_r, gm_r, gx_r = nnx.jit(fwd_grad)(ref, x)
  batch_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(("data", "fsdp", "fsdp_transpose", "expert"), None, None)
  )
  with jax.set_mesh(mesh):
    xs = jax.device_put(x, batch_sharding)
    out_n, gm_n, gx_n = nnx.jit(fwd_grad)(new, xs)

  errs = {
      "out": _rel(out_n, out_r),
      "d_x": _rel(gx_n, gx_r),
      "d_router": _rel(gm_n.gate.linear.kernel[...], gm_r.gate.linear.kernel[...]),
      "d_shared_gate_proj": _rel(gm_n.shared_expert.gate_proj.kernel[...], gm_r.shared_expert.gate_proj.kernel[...]),
      "d_shared_expert_gate": _rel(gm_n.shared_expert_gate.kernel[...], gm_r.shared_expert_gate.kernel[...]),
      "d_wi_0": _rel(gm_n.experts.routed.wi_0[...], gm_r.experts.gate_up_proj[...][..., :I]),
      "d_wi_1": _rel(gm_n.experts.routed.wi_1[...], gm_r.experts.gate_up_proj[...][..., I:]),
      "d_wo": _rel(gm_n.experts.routed.wo[...], gm_r.experts.down_proj[...]),
  }
  print(f"EP={ep} {variant} mesh={dict(mesh.shape)}: " + " ".join(f"{k}={v:.2e}" for k, v in errs.items()), flush=True)
  return max(errs.values())


def test_routed_parity():
  worst = max(run_case(1, "plain"), run_case(4, "ring"), run_case(4, "ringrs"))
  assert worst < 1e-5, worst


if __name__ == "__main__":
  args = sys.argv[1:] or ["1:plain", "4:ring", "4:ringrs"]
  worst_err = max(run_case(int(a.split(":")[0]), a.split(":")[1]) for a in args)
  print(f"WORST {worst_err:.3e}", "PASS" if worst_err < 1e-5 else "FAIL")
