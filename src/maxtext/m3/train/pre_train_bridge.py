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

"""Adapts `trainers.pre_train.train.loss_fn` to an m3 family's own loss function."""

import importlib
from typing import Any

import jax
import jax.numpy as jnp


def _m3_loss_module(config: Any):
  """Resolves the loss module from the registered constructor's family."""
  # Lazy: `train.py` imports this module eagerly.
  from maxtext.m3 import models as m3_models  # pylint: disable=import-outside-toplevel

  constructor = m3_models.MODEL_REGISTRY.get(config.model_name)
  if constructor is None:
    return None
  module = importlib.import_module(constructor.__module__)
  # Both the dense and tiled-CE paths call these family-level functions.
  loss_contract = ("compute_total_loss", "cross_entropy_loss", "router_load_balancing_loss")
  if not all(callable(getattr(module, name, None)) for name in loss_contract):
    return None
  return module


def is_m3_pretrain(config: Any) -> bool:
  """Whether the registered m3 model exposes the family-level loss contract."""
  return config.use_m3_model and _m3_loss_module(config) is not None


class _M3ForwardCapture:
  """Remembers the forward's outputs for the legacy `z_loss` / eval acceptance fields."""

  def __init__(self, model: Any):
    self._model = model
    self.logits = None
    self.aux = None
    self.mtp_logits = None

  def __call__(self, *args, **kwargs):
    out = self._model(*args, **kwargs)
    self.logits = out[0] if isinstance(out, (tuple, list)) else out
    if isinstance(out, (tuple, list)) and len(out) > 1:
      # `return_aux` returns `(logits, aux_dict)`; `return_mtp` alone returns `(logits, mtp_logits)`.
      second = out[1]
      if isinstance(second, dict):
        self.aux = second
        self.mtp_logits = second.get("mtp_logits")
      elif kwargs.get("return_mtp", False) and not kwargs.get("return_aux", False):
        self.mtp_logits = second
    return out

  def __getattr__(self, name):
    return getattr(self._model, name)


def _m3_eval_acceptance(intermediate_outputs, capture, config, target_mask, segment_ids, target_tokens):
  """Fills the `mtp_acceptance` / `logits` keys read by `calculate_mtp_acceptance_rate`."""
  if capture.logits is not None:
    intermediate_outputs["logits"] = capture.logits
  mtp_logits = capture.mtp_logits
  if mtp_logits is None or int(getattr(config, "mtp_eval_target_module", 0)) != 1:
    return
  if mtp_logits.shape[1] <= 1:
    return
  # MTP predicts token t+1 at position t, so the mask is shifted by one (no second forward).
  m = (
      target_mask[:, 1:].astype(jnp.float32)
      if target_mask is not None
      else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
  )
  if segment_ids is not None:
    m = m * ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
  mtp_preds = jnp.argmax(mtp_logits, axis=-1).astype(jnp.float32)
  intermediate_outputs["mtp_acceptance"] = {
      "mtp_block": {"mtp_preds": (mtp_preds,), "mtp_mask": (jnp.pad(m, ((0, 0), (0, 1))),)},
  }


def m3_loss_and_aux(model, config, data, is_train=True):
  """Returns the `train.loss_fn` contract for m3 families exporting `compute_total_loss`."""
  m3_modeling = _m3_loss_module(config)
  # Lazy imports keep `train.py` import-time light.
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel
  from maxtext.layers.multi_token_prediction import calculate_mtp_loss  # pylint: disable=import-outside-toplevel
  from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel

  input_tokens = data["inputs"]
  target_tokens = data["targets"]
  positions = data.get("inputs_position")
  segment_ids = data.get("inputs_segmentation")
  target_mask = data["targets_segmentation"] != 0
  router_coeff = float(getattr(config, "load_balance_loss_weight", 0.0))
  mtp_coeff = float(getattr(config, "mtp_loss_scaling_factor", 0.0))
  z_mult = float(getattr(config, "z_loss_multiplier", 0.0))
  num_tiles = int(getattr(config, "num_vocab_tiling", 1))
  eval_module = int(getattr(config, "mtp_eval_target_module", 0))

  capture_eval = not is_train and eval_module > 0
  capture = _M3ForwardCapture(model) if (z_mult > 0.0 or capture_eval) else model
  use_mtp = int(getattr(config, "mtp_num_layers", 0)) > 0
  mtp_loss_coeff = mtp_coeff if is_train else 0.0  # eval accepts MTP predictions, not MTP loss
  if num_tiles > 1 and not capture_eval:
    # Eval acceptance needs dense logits; tiled CE materializes none, so fall back below.
    from maxtext.m3.train import pre_train_tiled_ce  # pylint: disable=import-outside-toplevel

    total_loss, metrics = pre_train_tiled_ce.tiled_cross_entropy(
        capture,
        input_tokens,
        target_tokens,
        target_mask=target_mask,
        positions=positions,
        segment_ids=segment_ids,
        config=config,
        loss_module=m3_modeling,
        router_aux_coeff=router_coeff,
        mtp_loss_coeff=mtp_loss_coeff,
        use_mtp=use_mtp,
        is_train=is_train,
    )
  else:
    total_loss, metrics = m3_modeling.compute_total_loss(
        capture,
        input_tokens,
        target_tokens,
        target_mask=target_mask,
        positions=positions,
        segment_ids=segment_ids,  # original doc ids; MTP cross-doc masking needs them
        router_aux_coeff=router_coeff,  # drives `return_aux`
        mtp_loss_coeff=mtp_loss_coeff,
        use_mtp=use_mtp,
    )

  # m3 has no MLA/Compressed indexer KL, so no `indexer_loss` intermediate is fabricated.
  raw_mtp = jnp.atleast_1d(jnp.asarray(metrics.get("mtp_loss", 0.0) if is_train else 0.0, jnp.float32))
  lb_scaled = jnp.atleast_1d(jnp.asarray(router_coeff * metrics["router_loss"], jnp.float32))
  intermediate_outputs = {
      "mtp_losses": {
          "mtp_block": {"losses": raw_mtp, "weights": jnp.ones_like(raw_mtp)},
      },
      "decoder": {"moe_lb_loss": lb_scaled},
  }
  intermediate_outputs = moe.finalize_deferred_intermediates(intermediate_outputs, config)
  if capture_eval:
    _m3_eval_acceptance(intermediate_outputs, capture, config, target_mask, segment_ids, target_tokens)

  mtp_loss = calculate_mtp_loss(intermediate_outputs, config)
  lb_values = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_lb_loss")
  if lb_values:
    stacked = jnp.concatenate(lb_values)
    moe_lb_loss = jnp.sum(stacked) if moe.uses_megatron_seq_aux_loss(config) else jnp.mean(stacked)
  else:
    moe_lb_loss = jnp.asarray(0.0, jnp.float32)

  # `primary_loss` is the masked mean CE, so multiplying by total_weights recovers the token sum.
  eff_valid = target_mask if segment_ids is None else (target_mask & (segment_ids != 0))
  total_weights = jnp.sum(eff_valid).astype(jnp.float32)
  primary_loss = jnp.asarray(metrics["primary_loss"], jnp.float32)
  z_loss = jnp.asarray(0.0, jnp.float32)
  if "z_loss" in metrics:
    z_loss = jnp.asarray(metrics["z_loss"], jnp.float32)  # tiled CE already normalizes it
  elif z_mult > 0.0 and hasattr(capture, "logits") and capture.logits is not None:
    lse = jax.scipy.special.logsumexp(capture.logits.astype(jnp.float32), axis=-1)
    z_loss = jnp.sum(z_mult * jnp.square(lse) * eff_valid.astype(jnp.float32)) / jnp.maximum(total_weights, 1.0)
  xent_sum = (primary_loss + z_loss) * total_weights

  # Manual GA expects a token-summed objective, hence the `_add_aux_loss` scaling below.
  manual_ga = (
      is_train
      and int(getattr(config, "gradient_accumulation_steps", 1)) > 1
      and not getattr(config, "use_tunix_gradient_accumulation", False)
  )

  def _add_aux_loss(total, aux_loss):
    if manual_ga:
      return total + aux_loss * jnp.asarray(total_weights, jnp.float32)
    return total + aux_loss

  if manual_ga:
    loss = xent_sum
  else:
    # Empty batches produce no objective and no gradient.
    loss = jnp.where(total_weights > 0, total_loss + z_loss, jnp.asarray(0.0, jnp.float32))
  if manual_ga:
    loss = _add_aux_loss(loss, mtp_loss)
    loss = _add_aux_loss(loss, moe_lb_loss)

  # GA's `jax.lax.scan` carry adds `aux["indexer_loss"]`; Tunix GA scans too, so None is not addable in any GA>1.
  ga_indexer_loss = jnp.asarray(0.0, jnp.float32) if config.gradient_accumulation_steps > 1 else None

  aux = {
      "intermediate_outputs": intermediate_outputs,
      "xent_sum": xent_sum,
      "z_loss": z_loss,
      "total_weights": total_weights,
      "moe_lb_loss": moe_lb_loss,
      "mtp_loss": mtp_loss,
      "indexer_loss": ga_indexer_loss,
      "moe_bias_updates": None,
      "mtp_moe_bias_updates": None,
      "batch_stats": None,
      "has_moe_overflow": jnp.bool_(False),
      "moe_dropless_fallback_layers": jnp.int32(0),
      "diag_bias_values": [],
      "diag_bias_updates": [],
  }
  if getattr(config, "te_moe_block", False):
    aux.update(
        {
            "te_moe_capacity_overflow": jnp.bool_(False),
            "te_moe_max_total_recv_tokens": jnp.int32(0),
            "te_moe_recv_capacity_per_rank": jnp.int32(0),
        }
    )
  return loss, aux
