# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated RoPE-scaling overrides shared by Qwen training and export."""

import math
from typing import Any

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


_ALLOWED_RECIPE_KEYS = {
    "rope_theta",
    "rope_type",
    "partial_rotary_factor",
    "factor",
    "original_max_position_embeddings",
    "attention_factor",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
    "truncate",
    "short_factor",
    "long_factor",
    "low_freq_factor",
    "high_freq_factor",
}

_REQUIRED_KEYS_BY_TYPE = {
    "linear": {"factor"},
    "dynamic": {"factor"},
    "yarn": {"factor"},
    "llama3": {"factor", "low_freq_factor", "high_freq_factor"},
    "longrope": {"short_factor", "long_factor"},
}


def rope_scaling_overrides(config, rope_scaling: dict[str, Any]) -> dict[str, Any]:
    """Merge a validated scaling recipe into a loaded model's RoPE config.

    Transformers 5.x replaces ``rope_parameters`` wholesale when a bare
    recipe is passed to ``from_pretrained``.  Merging is therefore required
    to preserve vendor parameters such as Qwen3's ``rope_theta=1e6``.
    """
    unknown = set(rope_scaling) - _ALLOWED_RECIPE_KEYS
    if unknown:
        hint = (
            "; the legacy key 'type' must be spelled 'rope_type'"
            if "type" in unknown
            else ""
        )
        raise ValueError(
            f"unknown rope_scaling keys {sorted(unknown)}{hint}; "
            f"allowed: {sorted(_ALLOWED_RECIPE_KEYS)}"
        )
    params = getattr(config, "rope_parameters", None)
    if not params:
        raise ValueError(f"{type(config).__name__} has no rope_parameters to scale")
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and set(params).issubset(set(layer_types)):
        raise NotImplementedError(
            "per-layer-type RoPE configs are not supported by this Qwen path"
        )

    merged = {**params, **rope_scaling}
    merged.setdefault(
        "original_max_position_embeddings",
        config.max_position_embeddings,
    )
    rope_type = merged.get("rope_type", "default")
    if rope_type != "default" and rope_type not in ROPE_INIT_FUNCTIONS:
        raise ValueError(
            f"unknown rope_type {rope_type!r}; "
            f"available: {['default'] + sorted(ROPE_INIT_FUNCTIONS)}"
        )
    missing = _REQUIRED_KEYS_BY_TYPE.get(rope_type, set()) - set(merged)
    if missing:
        raise ValueError(f"rope_type {rope_type!r} requires keys {sorted(missing)}")

    factor = merged.get("factor")
    if factor is not None and (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError(
            f"rope_scaling factor must be a positive number, got {factor!r}"
        )
    original = merged["original_max_position_embeddings"]
    if isinstance(original, bool) or not isinstance(original, int) or original <= 0:
        raise ValueError(
            "original_max_position_embeddings must be a positive int, "
            f"got {original!r}"
        )

    overrides: dict[str, Any] = {"rope_parameters": merged}
    if factor is not None:
        extended = int(factor * original)
        if extended > config.max_position_embeddings:
            overrides["max_position_embeddings"] = extended
    return overrides
