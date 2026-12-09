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

"""Integer-label vocabulary-tiled CE for the m3 `pre_train` bridge.

Composes `utils/vocabulary_tiling.py`'s chunked `custom_vjp` with official m3 losses.
"""

from typing import Any

import jax
import jax.numpy as jnp

from maxtext.utils import vocabulary_tiling


# m3 output head is named `lm_head`; extend the official output-head filter.
_M3_OUTPUT_HEAD_PATH_KEYS = (*vocabulary_tiling._OUTPUT_HEAD_PATH_KEYS, "lm_head")


def _nnx_model(model: Any) -> Any:
  """Unwraps `pre_train_bridge._M3ForwardCapture` for `nnx.split`."""
  return getattr(model, "_model", model)


def _single_forward(model: Any, input_tokens, positions, segment_ids, *, return_aux: bool, return_mtp: bool):
  """One forward; resolves hidden states, aux and MTP logits from its output."""
  out = model(
      input_tokens,
      positions,
      segment_ids,
      return_hidden_states=True,
      return_aux=return_aux,
      return_mtp=return_mtp,
  )
  if isinstance(out, dict):
    hidden_states, aux = out["hidden_states"], out.get("aux")
    items = list(out.values())
  else:
    items = list(out) if isinstance(out, (tuple, list)) else [out]
    aux = next((item for item in items if isinstance(item, (dict, list, tuple))), None)
    hidden_states = next(item for item in items if getattr(item, "ndim", 0) == 3 and item.shape[-1] == _emb_dim(model))
  mtp_logits = aux.get("mtp_logits") if isinstance(aux, dict) else None
  if mtp_logits is None and return_mtp:
    # MTP logits live in the aux dict when present, else the last vocab-sized array.
    vocab_arrays = [item for item in items if getattr(item, "ndim", 0) == 3 and item.shape[-1] == _vocab_size(model)]
    mtp_logits = vocab_arrays[-1] if vocab_arrays else None
  return hidden_states, aux, mtp_logits


def _vocab_size(model: Any) -> int:
  return int(_nnx_model(model).config.vocab_size)


def _emb_dim(model: Any) -> int:
  return int(_nnx_model(model).config.emb_dim)


def tiled_cross_entropy(
    model: Any,
    input_tokens: jax.Array,
    target_tokens: jax.Array,
    *,
    config: Any,
    loss_module: Any,
    target_mask: jax.Array | None = None,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_coeff: float | None = None,
    mtp_loss_coeff: float | None = None,
    use_mtp: bool = True,
    is_train: bool = True,
) -> tuple[jax.Array, dict[str, Any]]:
  """`compute_total_loss`-shaped result with CE evaluated in vocab tiles.

  `vocab_tiling_nnx_loss`'s `custom_vjp` holds one chunk's logits and differentiates
  only output-head params; the integer-label CE gradient keeps the objective unchanged.
  Z-loss is normalized and detached; `total_loss` excludes it, matching `compute_total_loss`.

  Args:
    loss_module: The registered family's module, resolved by the bridge's capability probe.

  Returns:
    `(total_loss, metrics)`.
  """
  if router_aux_coeff is None:
    router_aux_coeff = getattr(_nnx_model(model).config, "load_balance_loss_weight", None)
  if router_aux_coeff is None:
    raise ValueError("router_aux_coeff must be specified or present in model.config.load_balance_loss_weight.")
  router_aux_coeff = float(router_aux_coeff)

  run_mtp = use_mtp and (_nnx_model(model).mtp is not None)
  need_aux = router_aux_coeff > 0.0
  tile_mtp = run_mtp and bool(getattr(config, "mtp_vocab_tiling", False))
  mtp_hidden = None
  if tile_mtp:
    # The MTP head is applied per vocab tile below, like the main head; no MTP logits are materialized.
    out = model(
        input_tokens,
        positions,
        segment_ids,
        return_hidden_states=True,
        return_aux=need_aux,
        return_mtp=True,
        return_mtp_hidden=True,
    )
    hidden_states = out[1]
    aux = out[0] if need_aux else None
    mtp_hidden = out[0]["mtp_hidden"] if need_aux else out[0]
    mtp_logits = None
  else:
    hidden_states, aux, mtp_logits = _single_forward(
        model, input_tokens, positions, segment_ids, return_aux=need_aux, return_mtp=run_mtp
    )
  # No dense full-vocab logits here; bridge must use `metrics["z_loss"]` instead of logsumexp.
  if hasattr(model, "_model"):
    model.logits = None
    model.mtp_logits = mtp_logits
    model.aux = aux

  eff_target_mask = target_mask
  if segment_ids is not None:
    seg_valid = (segment_ids != 0).astype(jnp.float32)
    eff_target_mask = seg_valid if eff_target_mask is None else (eff_target_mask.astype(jnp.float32) * seg_valid)
  eff_mask = jnp.ones_like(target_tokens, dtype=jnp.float32) if eff_target_mask is None else (eff_target_mask != 0)
  total_weights = jnp.sum(eff_mask).astype(jnp.float32)

  ce_with_z_sum, z_loss_sum = vocabulary_tiling.vocab_tiling_nnx_loss(
      _nnx_model(model),
      hidden_states,
      {"targets": target_tokens, "targets_segmentation": eff_mask},
      config,
      is_train,
      head_path_keys=_M3_OUTPUT_HEAD_PATH_KEYS,
      logits_dtype=jnp.float32,  # fp32 matches m3 cross_entropy_loss
  )
  denom = jnp.maximum(total_weights, 1.0)
  z_loss = jax.lax.stop_gradient(z_loss_sum) / denom
  primary_loss = ce_with_z_sum / denom - z_loss
  xent_sum = (primary_loss + z_loss) * total_weights

  mtp_aux_mask = None
  mtp_loss = None
  if tile_mtp and mtp_hidden is not None:
    m = (
        target_mask[:, 1:].astype(jnp.float32)
        if target_mask is not None
        else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
    )
    if segment_ids is not None:
      m = m * ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
    mtp_aux_mask = jnp.pad(m, ((0, 0), (0, 1)))
    # Position t predicts token t+1: shift targets left and give the last position zero weight, keeping the
    # full sequence length so the token count still divides into vocab tiles.
    mtp_targets = jnp.pad(target_tokens[:, 1:], ((0, 0), (0, 1)))
    mtp_sum, mtp_z_sum = vocabulary_tiling.vocab_tiling_nnx_loss(
        _nnx_model(model),
        mtp_hidden,
        {"targets": mtp_targets, "targets_segmentation": mtp_aux_mask},
        config,
        is_train,
        head_path_keys=_M3_OUTPUT_HEAD_PATH_KEYS,
        logits_dtype=jnp.float32,
    )
    mtp_loss = (mtp_sum - jax.lax.stop_gradient(mtp_z_sum)) / jnp.maximum(jnp.sum(mtp_aux_mask), 1.0)
  elif run_mtp and mtp_logits is not None:
    if mtp_logits.shape[1] <= 1:
      mtp_loss = jnp.array(0.0, dtype=jnp.float32)
      mtp_aux_mask = jnp.zeros_like(target_tokens, dtype=jnp.float32)
    else:
      m = (
          target_mask[:, 1:].astype(jnp.float32)
          if target_mask is not None
          else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
      )
      if segment_ids is not None:
        m = m * ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
      mtp_loss = loss_module.cross_entropy_loss(mtp_logits[:, :-1, :], target_tokens[:, 1:], mask=m)
      mtp_aux_mask = jnp.pad(m, ((0, 0), (0, 1)))

  router_loss = (
      loss_module.router_load_balancing_loss(
          aux,
          int(_nnx_model(model).config.num_experts),
          mask=target_mask,
          mtp_mask=mtp_aux_mask,
          segment_ids=segment_ids,
      )
      if need_aux
      else jnp.array(0.0, dtype=jnp.float32)
  )
  total_loss = primary_loss + router_aux_coeff * router_loss
  metrics = {
      "total_loss": total_loss,
      "primary_loss": primary_loss,
      "router_loss": router_loss,
      "z_loss": z_loss,
      "total_weights": total_weights,
      "xent_sum": xent_sum,
      "mtp_loss": jnp.array(0.0, dtype=jnp.float32),
  }

  if mtp_loss is not None:
    if mtp_loss_coeff is None:
      mtp_loss_coeff = getattr(_nnx_model(model).config, "mtp_loss_scaling_factor", None)
    if mtp_loss_coeff is None:
      raise ValueError("mtp_loss_coeff must be specified when MTP is enabled.")
    total_loss = total_loss + float(mtp_loss_coeff) * mtp_loss
    metrics["total_loss"], metrics["mtp_loss"] = total_loss, mtp_loss
  return total_loss, metrics
