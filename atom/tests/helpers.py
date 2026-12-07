# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES; Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the tests."""

import atom.attention as attention_module
import atom.chunked_training as chunked_module
import json
import models.qwen3.modeling_qwen3_atom as qwen3_module
import pytest
import torch
from atom.cache_multi_window import AtomMultiWindowCacheLayer
from contextlib import contextmanager
from models.qwen3.configuration_qwen3_atom import Qwen3ConfigAtom
from pathlib import Path
from types import SimpleNamespace
from utils import eager_flex_attention


def _tiny_gate_config(**overrides) -> Qwen3ConfigAtom:
    values = dict(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=32,
        dms_window_size=2, dms_paged_attention_block_size=1,
        dms_multi_window_enabled=True, dms_multi_window_scorer="qk", dms_compression_hinge_enabled=False,
        dms_memory_reads_loss_weight=1.0, dms_multi_window_score_scale=10.0,
        dms_multi_window_initial_alpha_bias=5.0, dms_multi_window_key_gate=True,
        dms_memory_reads_hinge=True,
    )
    values.update(overrides)
    return Qwen3ConfigAtom(**values)


def _eager(monkeypatch):
    monkeypatch.setattr(attention_module, "flex_attention", eager_flex_attention)
    monkeypatch.setattr(chunked_module, "flex_attention", eager_flex_attention)
    monkeypatch.setattr(torch, "compile", lambda fn=None, **_kwargs: fn)
    for name in ("prepare_attention_input", "post_process_attention_output"):
        monkeypatch.setattr(qwen3_module, name, getattr(qwen3_module, name)._torchdynamo_orig_callable)


class _FakeAccelerator:
    distributed_type = SimpleNamespace(name="NO")

    @contextmanager
    def no_sync(self, _model):
        yield

    def backward(self, loss, **_kwargs):
        loss.backward()


def _tiny_qwen_config() -> Qwen3ConfigAtom:
    return Qwen3ConfigAtom(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=16,
        dms_window_size=2,
        dms_paged_attention_block_size=1,
        dms_multi_window_enabled=True,
        dms_multi_window_scorer="qk",
        dms_compression_hinge_enabled=False,
        dms_memory_reads_loss_weight=0.1,
        dms_multi_window_score_scale=10.0,
        dms_multi_window_initial_alpha_bias=5.0,
    )


def read_cache(cache: AtomMultiWindowCacheLayer):
    """Return per page-batch row {orig_pos: (retention, key, value, klr)}; klr is the stored key."""
    result = []
    lengths = cache.cache_seq_lengths.tolist()
    for p in range(cache.page_batch):
        row = {}
        for j in range(lengths[p]):
            block = cache.block_table[p, j // cache.block_size].item()
            offset = j % cache.block_size
            key = cache.key_blocks[block, offset, 0].clone()
            row[cache.orig_pos[p, j].item()] = (
                cache.log_retention[p, j].item(),
                key,
                cache.value_blocks[block, offset, 0].clone(),
                key,
            )
        result.append(row)
    return result


def tiny_qwen3_dms_config(**kwargs) -> Qwen3ConfigAtom:
    """Create a small CPU-only Qwen3 atom config."""
    defaults = dict(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=16,
        dms_window_size=4,
        dms_paged_attention_block_size=2,
        dms_multi_window_rank=2,
    )
    defaults.update(kwargs)
    if (
        defaults.get("dms_memory_reads_loss_weight", 0.0) > 0
        and "dms_compression_hinge_enabled" not in kwargs
    ):
        defaults["dms_compression_hinge_enabled"] = False
    if defaults.get("dms_multi_window_enabled", False):
        defaults.setdefault("dms_multi_window_scorer", "qk")
        defaults.setdefault("dms_compression_hinge_enabled", False)
        defaults.setdefault("dms_memory_reads_loss_weight", 1.0)
    return Qwen3ConfigAtom(**defaults)
STUDENTS = {"mw": "atom-llm/atom-Qwen3-4B-Thinking-2507-refmem", "sw": "atom-llm/atom-Qwen3-4B-Thinking-2507-dms"}
GATE_ONLY = dict(dms_multi_window_enabled=True, dms_multi_window_gate_only=True, dms_multi_window_scorer=None)
TINY = dict(num_hidden_layers=2, hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            intermediate_size=128, vocab_size=512)


def real_config(arm: str) -> dict:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(STUDENTS[arm], "config.json")
    if not isinstance(path, str):
        pytest.skip(f"{STUDENTS[arm]} config.json is not in the local Hub cache")
    cfg = json.loads(Path(path).read_text())
    return {**cfg, **(GATE_ONLY if arm == "sw" else {})}
