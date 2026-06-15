# Megatron Core Latent-Class Prior Routing Patch

## Selected Base

Base repository: `external/Megatron-LM`

Reason:
- Maintained by NVIDIA as Megatron-LM / Megatron Core.
- Production-oriented MoE stack with router, token dispatcher, expert parallelism, and model-zoo support.
- Public MoE support covers DeepSeek, Qwen, and Mixtral style models.
- Better research base than a low-citation standalone MoE paper repo because the router change lands in a real large-scale training framework.

## Implemented Idea

The patch implements latent-class prior routing as a soft additive bias:

```text
router_logits = router_logits + beta * p(c|x) @ B_class_to_expert
```

This preserves Megatron's token-level Top-K router. It does not hard-mask expert candidates and does not turn WebOrganizer classes into fixed expert pools.

## WebOrganizer Data Interface

Processed data:
- `data_clustering/weborganizer_router/splits/router_train.jsonl`
- `data_clustering/weborganizer_router/splits/router_val.jsonl`
- `data_clustering/weborganizer_router/splits/router_test.jsonl`

Adapter:
- `data_clustering/weborganizer_router/router_model/megatron_latent_prior_adapter.py`

The adapter converts `p_k24_top` or online centroid-router output into dense `latent_router_prior` tensors accepted by `MoELayer.forward`.
It also exposes JSONL-to-LM helpers that produce `tokens`, `labels`, `position_ids`,
`loss_mask`, `padding_mask`, and `latent_router_prior` batches for GPT-style
Megatron training.

## Main Code Changes

- `external/Megatron-LM/megatron/core/transformer/moe/router.py`
  - normalizes `latent_router_prior`
  - optionally smooths it along the sequence dimension
  - learns `B_class_to_expert`
  - injects additive prior bias into router logits
  - optionally adds class-expert mutual information modularity loss

- `external/Megatron-LM/megatron/core/transformer/moe/moe_layer.py`
  - threads `latent_router_prior` from `MoELayer.forward` to the router

- `external/Megatron-LM/megatron/core/transformer/transformer_layer.py`
  - passes `latent_router_prior` through MoE transformer layers only
  - disables local CUDA graph / chunked dense-MLP shortcuts when a dynamic prior is present

- `external/Megatron-LM/megatron/core/transformer/transformer_block.py`
  - threads `latent_router_prior` through standard decoder block forward and recompute paths

- `external/Megatron-LM/megatron/core/models/gpt/gpt_model.py`
  - exposes `latent_router_prior` on `GPTModel.forward`
  - aligns token-level priors with sequence-parallel decoder layout

- `external/Megatron-LM/megatron/core/transformer/transformer_config.py`
  - adds latent-prior router configuration fields

- `external/Megatron-LM/megatron/core/recompute.py`
  - preserves `latent_router_prior` across activation checkpointing

- `configs/megatron_weborganizer_latent_prior.yaml`
  - records the WebOrganizer k24 configuration snippet

## Runtime Interface

Call the GPT model with a batch-level prior:

```python
loss = model(
    input_ids=tokens,
    position_ids=position_ids,
    attention_mask=attention_mask,
    labels=labels,
    loss_mask=loss_mask,
    padding_mask=padding_mask,
    latent_router_prior=latent_router_prior,  # [batch, 24]
)
```

For token-level priors, `[seq, batch, 24]` and `[batch, seq, 24]` are accepted.
Batch-level `[batch, 24]` is the recommended path for WebOrganizer document classes.

## Minimal Experiment Baselines

Use the same Megatron MoE architecture and compare:
- Vanilla Top-K router
- Random latent prior
- WebOrganizer latent prior without persistence
- WebOrganizer latent prior with persistence
- Hard class/group expert pool
- DeepSeek-style expert bias only
