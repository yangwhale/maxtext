# Branch `hunyuan4`: Hunyuan 4 on MaxText

This branch is upstream [AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) plus the changes we
used to run Hunyuan 4 (Hy4, the architecture of the public
[Hy4-preview](https://huggingface.co/tencent/Hy4-preview) checkpoint) on TPU and to align its numerics with the GPU
(Megatron-Core) reference. It is published as a single commit on top of the upstream commit it was developed
against, so `git diff HEAD~1` shows the whole change set.

The numerical alignment work that drove these changes (method, golden runs, per-level checks, the full switch
matrix and which switches each run uses) is in [yangwhale/janus](https://github.com/yangwhale/janus), under
`models/hunyuan4/`. In the janus documents, "the Hunyuan 4 integration branch of maxtext" means this branch.

## Model

- Built on the DeepSeek decoder (`src/maxtext/models/deepseek.py`): MLA with an elementwise output gate, DSA indexer
  with IndexCache (`indexer_share_interval`), hyper-connections (mHC / iHC, optional Pallas kernels in
  `src/maxtext/kernels/ihc/`), HC head, MTP, sigmoid routing with expert bias.
- Configs in `src/maxtext/configs/models/`: `hy4-preview.yml` (full model), `hy4-mid.yml` (~5.19B), `hy4-mini.yml`
  (~0.43B) and `hy4-tiny.yml` (unit tests), all with the same checkpoint reading.
- HF -> MaxText checkpoint conversion for Hy4-preview, de-interleaving the q_pe / k_pe columns at conversion
  (`checkpoint_rope_interleave`).

## Switches

All default to off (upstream behaviour) unless noted. Most have a unit test under `tests/unit/`.

Precision of activations, weights and gradients:

| Switch | What it does |
|---|---|
| `rmsnorm_single_rounding`, `rmsnorm_scale_grad_fp32`, `rmsnorm_scale_grad_gpu_order` | RMSNorm rounds once; scale gradient in FP32, or summed in the TE / Megatron order |
| `mlp_activation_round_per_op`, `mlp_fused_fc1_dgrad` | Gated MLP rounding per op; SwiGLU up-projection input gradient rounded once, as a fused fc1 |
| `dense_fp32_accumulation` | DenseGeneral FP32 accumulation, rounded once |
| `logits_dense_wgrad_fp32`, `logits_matmul_precision` | Output head: weight gradient in FP32; its own matmul precision |
| `embedding_grad_fp32` | Token-embedding gradient accumulates in FP32 (correct under data parallelism + gradient accumulation) |
| `embedding_grad_fp32_local_bf16_comm` | FP32 local scatter-add, rounded to BF16 once, BF16 data-parallel all-reduce |
| `embedding_shard_over_data` | Shard only the embedding table's hidden dim over `data`, so pure data parallelism partitions it like FSDP |
| `router_matmul_precision`, `routed_gate_bf16_rounding`, `moe_router_grad_from_wo_input`, `moe_mcore_prob_before_fc2` | Router precision and Megatron-Core ordering of the routing weight |
| `float32_qk_product`, `float32_logits` | Now also honoured by MLA (passed through to AttentionOp) |
| `splash_dsinks_fp32`, `splash_dsinks_gpu_order` | Attention-sink gradient in FP32, or in the Megatron-Core order |
| `transcendental_accuracy_highest`, `transcendental_log_freebsd`, `accurate_sigmoid_*`, `accurate_silu_*` | Accurate FP32 exp / log / sigmoid / silu, per call site |
| `ihc_force_bf16_rounding`, `ihc_stream_sum_unrolled`, `hc_matmul_precision` | Hyper-connection rounding and precision |
| `ihc_stream_grad_gpu_order` (`_parts`, `_skip_hc_head`) | iHC and HC head: Megatron-Core BF16 rounding of the stream cotangent (per use, autograd order) and of the branch output |
| `branch_input_grad_gpu_order` (`_parts`) | Attention / MoE input: Megatron-Core BF16 rounding of the gradient summed over its uses |
| `forward_bf16_rounding` (`_parts`) | Keep the forward BF16 roundings XLA may elide: attention gate, fc1 outputs, routed act × up |
| `hc_head_dgrad_force_bf16_rounding` (`_mode`) | Output head input gradient rounded to BF16 before the final norm's backward |
| `plain_residual_force_bf16_rounding` | Plain residual sums (e.g. the MTP layer) rounded to BF16 |

Megatron-Core compatibility (optimizer, losses, indexer):

| Switch | What it does |
|---|---|
| `muon_mcore_nesterov`, `muon_adam_plain`, `muon_adam_accurate`, `muon_mcore_ns_normalize`, `muon_mcore_ns_bf16`, `muon_exclude_ihc`, `muon_fuse_glu`, `muon_attention_gate_whole_matrix` | Muon details as Megatron-Core / emerging_optimizers |
| `qk_clip_mcore_denominator`, `qk_clip_max_logit_exclude_sink`, `qk_clip_log_per_head` | QK-Clip details and logging |
| `indexer_fp32_scores`, `indexer_weights_proj_bf16_weight`, `indexer_kd_mcore_weight`, `indexer_kd_mcore_log`, `indexer_kd_generalized_kl` | DSA indexer scoring and KD loss |
| `mtp_loss_mcore_per_rank`, `mtp_input_post_final_norm`, `mtp_input_shared_final_norm` | MTP loss weighting and input (`mtp_input_shared_final_norm` reuses the head's final-norm output) |

Memory and speed: `remat_policy: save_everything`, `moe_out` / `moe_expert_weights` / `attention_gate` remat
choices, `use_ihc_pallas_kernel`, `gmm_v2_native_transpose_rhs`, `indexer_kth_select`,
`splash_static_causal_partial_mask`, `moe_dropless_retry`.

Diagnostics (no numerical effect): `debug_forced_routing_deepseek`, `debug_forced_indexer_topk`,
`debug_capture_choices`, `debug_routing_digest`, `debug_sow_indexer`, `log_indexer_loss_per_layer`.

Diagnostic numerics probes (change rounding only to locate a difference, not for production): `rmsnorm_cotangent_bf16_rounding`,
`rmsnorm_final_rounding`, `rope_bf16_gpu_form`, `hc_head_force_bf16_rounding` (`_forward_only`),
`mtp_hc_head_param_stop_gradient`.

## Branch `hunyuan4-dsa`: DSA sparse-attention training kernels

The `hunyuan4-dsa` branch is this branch plus the DeepSeek Sparse Attention (DSA) training kernels we use for
Hunyuan 4 at long context on TPU7x: the main attention runs only on the indexer's top-k keys, with the gather /
scatter of the selected key rows on SparseCore and the attention math on TensorCore.

- `src/maxtext/kernels/dsa/`: the sparse MLA kernels (`sparse_mla_sc.py`: SparseCore gather, in-place dKV
  scatter-add, chunked forward / backward with a custom VJP; `sparse_mla_tc.py`: the TensorCore Pallas kernels),
  the union / segment metadata (`meta.py`, `bitonic.py`), the SparseCore top-k (`sc_topk.py`) and the streamed
  dense indexer distillation (`dense_kd.py`).
- `src/maxtext/layers/dsa_sparse.py`: the layer-level entry points (indexer scoring and top-k by query chunk,
  union metadata, the sparse attention with its in-kernel indexer KL, the XLA reference paths).
- The `dsa_*` configuration keys (`src/maxtext/configs/types.py` class `DsaSparseAttention`, defaults in
  `base.yml`), with the current recommended settings as defaults: among them `dsa_scatter_fence` (SparseCore write
  fence between query blocks in the in-place dKV scatter-add), `dsa_bwd_gather_slots` / `dsa_fwd_gather_slots`
  (staging in fixed rotating buffers: chunk n gathers in place into the buffer chunk n - `dsa_inflight` hands back),
  `dsa_scatter_load_slots`, `dsa_topk_rotate_rows`, `dsa_topk_fuse_take`.
- Unit tests in `tests/unit/dsa_*_test.py` (CPU: TensorCore kernels in Pallas interpret mode, SparseCore gather and
  scatter replaced by XLA stand-ins); the MRoPE test that sits in `dsa_q_split_test.py` in our development tree is left out,
  as the MRoPE it tests is not in this branch).

Not included yet: the decoder wiring that turns `dsa_sparse_attention=True` on in the Hy4 decoder of this branch
(IndexCache groups carrying the top-k state, the group-level indexer KD, the training-loop statistics). The keys are
there and validated, but the decoder does not call the kernels yet.

The kernel code is that of our development commit `509b0e00a`: comments, docstrings, some configuration
descriptions and two test names were reworded; `kernels/dsa/` and `layers/dsa_sparse.py` are otherwise identical
(same AST without docstrings; an offline TPU7x compile of the sparse MLA forward and backward with the default
`dsa_*` settings gives the same optimized HLO apart from source locations). Outside those, the branch adds only
`attention_mla.indexer_scores` and a stub `moe.expert_ag_metadata` that `dsa_sparse.py` imports. It was developed
against jax 0.12.1, libtpu 0.0.53.1 and tokamax 0.0.17 (`dsa_topk_impl="tokamax"` uses
tokamax's top-k).
