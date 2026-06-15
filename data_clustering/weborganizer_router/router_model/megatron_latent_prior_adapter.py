"""Adapters from WebOrganizer router outputs to Megatron latent router priors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch is optional for offline data prep.
    torch = None

try:
    from .weborganizer_latent_router import WebOrganizerLatentRouter
except ImportError:  # pragma: no cover - direct script/module usage.
    from weborganizer_latent_router import WebOrganizerLatentRouter


def dense_prior_from_topk(
    top_pairs: Iterable[tuple[int, float]],
    num_classes: int = 24,
    floor: float = 0.0,
) -> np.ndarray:
    """Convert sparse [(class_id, prob), ...] pairs to a normalized dense prior."""
    prior = np.full(num_classes, floor, dtype=np.float32)
    for class_id, prob in top_pairs:
        if 0 <= int(class_id) < num_classes:
            prior[int(class_id)] += float(prob)
    total = float(prior.sum())
    if total <= 0.0:
        prior.fill(1.0 / num_classes)
    else:
        prior /= total
    return prior


def example_to_dense_prior(
    example: dict,
    num_classes: int = 24,
    topk_field: str = "p_k24_top",
    label_field: str = "official_k24",
) -> np.ndarray:
    """Return p(c|x) for one WebOrganizer example.

    Prefer the centroid router posterior stored in `p_k24_top`. If only the official
    label is present, return a one-hot posterior.
    """
    if topk_field in example and example[topk_field]:
        return dense_prior_from_topk(example[topk_field], num_classes=num_classes)
    if label_field in example and example[label_field] is not None:
        prior = np.zeros(num_classes, dtype=np.float32)
        prior[int(example[label_field])] = 1.0
        return prior
    return np.full(num_classes, 1.0 / num_classes, dtype=np.float32)


def texts_to_dense_priors(
    texts: Iterable[str],
    router: Optional[WebOrganizerLatentRouter] = None,
    num_classes: int = 24,
) -> np.ndarray:
    """Run the centroid router over raw texts and return dense k24 priors."""
    router = router or WebOrganizerLatentRouter()
    priors = []
    for text in texts:
        routed = router.route(text, top_k=num_classes)
        priors.append(dense_prior_from_topk(routed["p_k24_top"], num_classes=num_classes))
    return np.stack(priors, axis=0)


def expand_batch_prior_to_sequence(prior: np.ndarray, seq_length: int) -> np.ndarray:
    """Expand [batch, classes] priors to Megatron's [seq, batch, classes] layout."""
    prior = np.asarray(prior, dtype=np.float32)
    if prior.ndim == 1:
        prior = prior[None, :]
    if prior.ndim != 2:
        raise ValueError("prior must have shape [classes] or [batch, classes].")
    return np.broadcast_to(prior[None, :, :], (seq_length, prior.shape[0], prior.shape[1])).copy()


def to_torch_latent_router_prior(
    prior: np.ndarray,
    seq_length: Optional[int] = None,
    device: Optional[str] = None,
):
    """Convert dense priors to a torch tensor accepted by `MoELayer.forward`."""
    if torch is None:
        raise ImportError("torch is required to build a Megatron latent_router_prior tensor.")
    if seq_length is not None:
        prior = expand_batch_prior_to_sequence(prior, seq_length=seq_length)
    return torch.as_tensor(prior, dtype=torch.float32, device=device)


def iter_jsonl_examples(path: str | Path, encoding: str = "utf-8-sig") -> Iterator[dict]:
    """Yield WebOrganizer router examples from a JSONL split."""
    with Path(path).open("r", encoding=encoding) as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def encode_text_ids(tokenizer, text: str, add_special_tokens: bool = False) -> list[int]:
    """Tokenize text with either a HF tokenizer or a tokenizers.Tokenizer-like object."""
    try:
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        encoded = tokenizer.encode(text)

    if hasattr(encoded, "ids"):
        return [int(token_id) for token_id in encoded.ids]
    if isinstance(encoded, dict):
        return [int(token_id) for token_id in encoded["input_ids"]]
    return [int(token_id) for token_id in encoded]


def build_lm_training_sample(
    example: dict,
    tokenizer,
    seq_length: int,
    num_classes: int = 24,
    text_field: str = "text",
    topk_field: str = "p_k24_top",
    label_field: str = "official_k24",
    pad_token_id: int = 0,
    eod_token_id: Optional[int] = None,
    append_eod: bool = True,
) -> dict[str, np.ndarray]:
    """Build one Megatron-style LM sample with a document-level latent router prior."""
    token_ids = encode_text_ids(tokenizer, str(example.get(text_field, "")))
    if append_eod and eod_token_id is not None:
        token_ids.append(int(eod_token_id))

    max_tokens = seq_length + 1
    valid_tokens = min(len(token_ids), max_tokens)
    padded = token_ids[:max_tokens]
    if len(padded) < max_tokens:
        padded.extend([int(pad_token_id)] * (max_tokens - len(padded)))

    tokens = np.asarray(padded[:-1], dtype=np.int64)
    labels = np.asarray(padded[1:], dtype=np.int64)
    loss_mask = np.zeros(seq_length, dtype=np.float32)
    loss_mask[: max(valid_tokens - 1, 0)] = 1.0

    return {
        "tokens": tokens,
        "labels": labels,
        "position_ids": np.arange(seq_length, dtype=np.int64),
        "loss_mask": loss_mask,
        "padding_mask": tokens == int(pad_token_id),
        "latent_router_prior": example_to_dense_prior(
            example,
            num_classes=num_classes,
            topk_field=topk_field,
            label_field=label_field,
        ),
    }


def collate_lm_training_samples(
    samples: Sequence[dict[str, np.ndarray]],
    as_torch: bool = False,
    device: Optional[str] = None,
) -> dict[str, np.ndarray]:
    """Stack LM samples into a batch accepted by GPTModel.forward."""
    if not samples:
        raise ValueError("samples must be non-empty.")

    batch = {key: np.stack([sample[key] for sample in samples], axis=0) for key in samples[0]}
    if not as_torch:
        return batch
    if torch is None:
        raise ImportError("torch is required when as_torch=True.")
    return {key: torch.as_tensor(value, device=device) for key, value in batch.items()}


def iter_lm_training_samples(
    path: str | Path,
    tokenizer,
    seq_length: int,
    limit: Optional[int] = None,
    **sample_kwargs,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield Megatron-style LM samples from a WebOrganizer router JSONL split."""
    for index, example in enumerate(iter_jsonl_examples(path)):
        if limit is not None and index >= limit:
            break
        yield build_lm_training_sample(
            example=example,
            tokenizer=tokenizer,
            seq_length=seq_length,
            **sample_kwargs,
        )
