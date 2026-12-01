"""Model loading, validation, and vocabulary extraction for `m2v_distill`."""

from __future__ import annotations

from typing import Any

import numpy as np

FLAG_HAS_COL_SCALES = 1 << 0
FLAG_LOWERCASE = 1 << 1
FLAG_WORDPIECE = 1 << 2
FLAG_SPLIT_CAMEL = 1 << 3
NO_UNK_ID = 0xFFFFFFFF
MAX_VOCAB_SIZE = 65535


def validate_weight_matrix(weights: np.ndarray, dims: int) -> np.ndarray:
    """Validate weight matrix shape, vocab limit, and finiteness."""
    arr = np.asarray(weights, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D weight matrix, got {arr.ndim}D")
    if arr.shape[1] != dims:
        raise ValueError(f"expected {dims} dimensions, got {arr.shape[1]}")
    if arr.shape[0] > MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size {arr.shape[0]} exceeds v1 limit {MAX_VOCAB_SIZE}")
    if not np.isfinite(arr).all():
        raise ValueError("weight matrix contains NaN or Inf values")
    return arr


def _detect_lowercase(tokenizer: Any) -> bool:
    normalizer = getattr(tokenizer, "normalizer", None)
    if normalizer is None:
        return False
    if getattr(normalizer, "lowercase", False):
        return True
    desc = str(normalizer).lower()
    return "lowercase=true" in desc or '"lowercase":true' in desc or '"lowercase": true' in desc


def _detect_wordpiece(tokenizer: Any, has_hash_prefix: bool) -> bool:
    if has_hash_prefix:
        return True
    model = getattr(tokenizer, "model", None)
    if model is None:
        return False
    return "wordpiece" in type(model).__name__.lower() or "wordpiece" in str(model).lower()


def extract_vocab_and_flags(
    tokenizer: Any,
) -> tuple[list[tuple[int, int, int]], bytearray, int, int]:
    """Extract sorted token spans, contiguous UTF-8 blob, header flags, and unk_id."""
    vocab_map: dict[str, int] = tokenizer.get_vocab()
    if len(vocab_map) > MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size {len(vocab_map)} exceeds v1 limit {MAX_VOCAB_SIZE}")

    sorted_items = sorted(vocab_map.items(), key=lambda kv: kv[1])
    strings_blob = bytearray()
    entries: list[tuple[int, int, int]] = []
    has_hash_prefix = False

    for token, token_id in sorted_items:
        if token.startswith("##"):
            has_hash_prefix = True
        encoded = token.encode("utf-8")
        str_offset = len(strings_blob)
        strings_blob.extend(encoded)
        entries.append((int(token_id), str_offset, len(encoded)))

    flags = 0
    if _detect_lowercase(tokenizer):
        flags |= FLAG_LOWERCASE
    if _detect_wordpiece(tokenizer, has_hash_prefix):
        flags |= FLAG_WORDPIECE

    unk_raw = tokenizer.token_to_id("[UNK]")
    unk_id = int(unk_raw) if unk_raw is not None else NO_UNK_ID
    return entries, strings_blob, flags, unk_id


def load_f32_model(
    model_name: str,
    dims: int,
    *,
    pretrained_m2v: bool = False,
    apply_zipf: bool = True,
    vocab: list[str] | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, Any]:
    """Distill or load a Model2Vec model and return `(f32_weights, tokenizer)`."""
    if pretrained_m2v:
        from model2vec import StaticModel

        model = StaticModel.from_pretrained(model_name)
        weights = np.asarray(model.embedding, dtype=np.float32)
        if weights.ndim == 2:
            if weights.shape[1] < dims:
                raise ValueError(
                    f"pretrained model has {weights.shape[1]} dims, fewer than requested --dims {dims}"
                )
            if weights.shape[1] > dims:
                weights = weights[:, :dims]
    else:
        import inspect

        from model2vec.distill import distill

        sig = inspect.signature(distill).parameters
        kwargs: dict[str, Any] = {
            "model_name": model_name,
            "pca_dims": dims,
            "vocabulary": vocab,
            "device": device,
            "quantize_to": "float32",
        }
        if "apply_zipf" in sig:
            kwargs["apply_zipf"] = apply_zipf
        elif "sif_coefficient" in sig:
            kwargs["sif_coefficient"] = 0.0001 if apply_zipf else None

        model = distill(**kwargs)
        weights = np.asarray(model.embedding, dtype=np.float32)

    return validate_weight_matrix(weights, dims), model.tokenizer
