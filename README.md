# MoE Soft Routing with Latent Data-Class

This repository contains a Megatron Core based prototype for soft MoE routing with
external latent data-class priors.

## Main Idea

The router keeps Megatron's token-level Top-K expert selection, but adds a soft
class-conditioned expert bias:

```text
router_logits = router_logits + beta * p(c|x) @ B_class_to_expert
```

The latent class posterior `p(c|x)` can come from WebOrganizer document or segment
clusters. The implementation deliberately avoids hard class-to-expert pools, so
the token router can still select experts globally.

## Key Paths

- `external/Megatron-LM/`: sparse Megatron-LM/Megatron Core checkout with the router patch.
- `data_clustering/weborganizer_router/router_model/`: WebOrganizer router adapter and metadata.
- `configs/megatron_weborganizer_latent_prior.yaml`: recommended config snippet.
- `megatron_latent_class_prior_patch_notes.md`: implementation notes.
- `moe_related_work_survey.md`: related-work positioning.

## Data Policy

Large WebOrganizer raw shards, JSONL training splits, numpy arrays, and generated
PDF/image artifacts are intentionally excluded from git. The code expects those
artifacts to be prepared locally when running data or training experiments.
