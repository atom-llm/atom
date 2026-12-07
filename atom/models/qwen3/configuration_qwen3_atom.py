# Adapted from https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3/configuration_qwen3.py

# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3 model configuration."""

from atom.core import drop_removed_config_keys, setup_compile_limit_for_dms
from transformers import Qwen3Config


class Qwen3ConfigAtom(Qwen3Config):
    """Eviction configuration for Qwen3 model."""

    def __init__(
        self,
        dms_alpha_scale: float = 100.0,
        dms_initial_alpha_offset: float = 5.0,
        dms_window_size: int = 512,
        dms_paged_attention_block_size: int = 256,
        dms_disable_eviction: bool = False,
        dms_tau: float = 0.1,
        dms_compile_limit: int | None = 72,
        dms_preallocate_for_tokens: int = 4096,
        dms_memory_reads_loss_weight: float = 0.0,
        dms_compression_hinge_enabled: bool = True,
        dms_multi_window_enabled: bool = False,
        dms_multi_window_scorer: str | None = None,
        dms_multi_window_rank: int = 16,
        dms_multi_window_score_scale: float = 100.0,
        dms_multi_window_initial_alpha_bias: float = 8.0,
        dms_multi_window_eval_tau: float | None = None,
        dms_multi_window_key_gate: bool = False,
        dms_multi_window_gate_only: bool = False,
        dms_memory_reads_hinge: bool = False,
        **kwargs,
    ):
        """Initialize the Qwen3ConfigAtom model.

        Args:
        dms_alpha_scale: scaling factor for eviction decision logits.
        dms_initial_alpha_offset: initial offset for eviction decision logits.
        dms_window_size: local window size.
        dms_paged_attention_block_size: block size for paged cache.
        dms_disable_eviction: turns adapter eviction models into vanilla models.
        dms_tau: Temperature for eviction decision logits.
        dms_compile_limit: Torch.compile limit.
        dms_preallocate_for_tokens: Preallocate space for tokens in kv-cache.
        dms_memory_reads_loss_weight: Weight for direct cumulative memory-read loss.
        dms_compression_hinge_enabled: Whether to apply the target-frac compression hinge loss.
        dms_multi_window_enabled: Enable low-rank pairwise multi-window train-time gating.
        dms_multi_window_scorer: Eviction scorer, named explicitly under multi-window: "qk"
            (full-dim F per KV head on the GQA-mean post-RoPE query, scored against post-RoPE
            keys), the only one.
        dms_multi_window_rank: Unused; accepted because exported configs name it.
        dms_multi_window_score_scale: Scale for multi-window raw pair scores.
        dms_multi_window_initial_alpha_bias: Fixed initial keep-logit bias for multi-window gates.
        dms_multi_window_eval_tau: Inference-only temperature of the multi-window retention (eviction
            prefill and decode cache). None (default) = dms_tau: inference evicts at the training
            temperature, the operating point the trained policy was fitted at. A value replaces it
            (1.0 = training's expected per-crossing survival sigmoid(x), noise-free; compounded over
            crossings it evicts more than the training temperature and costs accuracy).
        dms_multi_window_key_gate: add the one-shot gate's key-side term, alpha_scale *
            dms_proj_alpha(norm(h_k)), to every multi-window keep logit of key k: a content
            prior computed once at production that no boundary query re-reads (zero at the
            start; dms_proj_alpha then trains under multi-window).
        dms_multi_window_gate_only: one-shot eviction on the multi-window path: the keep logit
            is minus the one-shot gate's close logit (dms_alpha_scale * dms_proj_alpha(norm(h_k))
            - dms_initial_alpha_offset), with no scorer term and no scorer parameters, and it
            enters a key's first crossing only, so a key closes iff the one-shot gate closes it.
            Implies the key gate. Needs dms_multi_window_enabled; names no scorer.
        dms_memory_reads_hinge: the memory-reads loss becomes a one-sided hinge per row at the
            scheduled target, dms_memory_reads_loss_weight * max(0, reads - 1 / target_cr), the
            target annealed by the CR schedule (initial_cr -> final_cr at final_step, then held).
            Its value is the reads of the evaluation rule (no noise, the inference temperature:
            the inference cache's evictions), its gradient the noisy straight-through reads'.
        """
        removed_config_keys = {
            "dms_memory_reads_loss_normalize_by_length",
            "memory_reads_loss_normalize_by_length",
            "dms_cr",
            "cr",
            "dms_multi_window_prior",
            "dms_multi_window_target",
            "dms_multi_window_max_windows",
            "dms_multi_window_initial_keep_prob",
            "dms_multi_window_init_std",
            "multi_window_prior",
            "multi_window_target",
            "multi_window_max_windows",
            "multi_window_initial_keep_prob",
            "multi_window_init_std",
        }
        drop_removed_config_keys(kwargs)
        stale_keys = sorted(removed_config_keys.intersection(kwargs))
        assert not stale_keys, (
            "removed eviction config fields are not supported: "
            f"{', '.join(stale_keys)}"
        )

        self.dms_alpha_scale = dms_alpha_scale
        self.dms_initial_alpha_offset = dms_initial_alpha_offset
        self.dms_window_size = dms_window_size
        self.dms_paged_attention_block_size = dms_paged_attention_block_size
        self.dms_disable_eviction = dms_disable_eviction
        self.dms_tau = dms_tau
        self.dms_compile_limit = dms_compile_limit
        self.dms_preallocate_for_tokens = dms_preallocate_for_tokens
        self.dms_memory_reads_loss_weight = dms_memory_reads_loss_weight
        self.dms_compression_hinge_enabled = dms_compression_hinge_enabled
        self.dms_multi_window_enabled = dms_multi_window_enabled
        self.dms_multi_window_scorer = dms_multi_window_scorer
        self.dms_multi_window_rank = dms_multi_window_rank
        self.dms_multi_window_score_scale = dms_multi_window_score_scale
        self.dms_multi_window_initial_alpha_bias = dms_multi_window_initial_alpha_bias
        self.dms_multi_window_eval_tau = dms_multi_window_eval_tau
        for removed in ("dms_multi_window_crossing_bias", "dms_multi_window_decider_decay",
                        "dms_multi_window_sink_tokens", "dms_multi_window_eval_sink_tokens",
                        "dms_multi_window_key_gate_first_crossing"):
            assert not kwargs.get(removed), f"{removed} is no longer implemented"
        self.dms_multi_window_key_gate = bool(dms_multi_window_key_gate)
        self.dms_multi_window_gate_only = bool(dms_multi_window_gate_only)
        assert not (self.dms_multi_window_gate_only and dms_multi_window_scorer), "dms_multi_window_gate_only has no scorer"
        self.resolve_gate_only()
        self.dms_memory_reads_hinge = bool(dms_memory_reads_hinge)
        if self.dms_memory_reads_hinge:
            assert dms_memory_reads_loss_weight > 0, (
                "dms_memory_reads_hinge needs dms_memory_reads_loss_weight > 0 (the hinge weight)"
            )
        if self.dms_multi_window_key_gate:
            assert dms_multi_window_enabled, "dms_multi_window_key_gate needs dms_multi_window_enabled"

        assert self.dms_paged_attention_block_size > 0, (
            f"dms_paged_attention_block_size: {self.dms_paged_attention_block_size} is not greater than 0"
        )
        assert self.dms_window_size > self.dms_paged_attention_block_size, (
            f"dms_window_size: {self.dms_window_size} "
            f"is not greater than dms_paged_attention_block_size: {self.dms_paged_attention_block_size}"
        )
        assert self.dms_memory_reads_loss_weight >= 0, (
            f"dms_memory_reads_loss_weight: {self.dms_memory_reads_loss_weight} is negative"
        )
        assert self.dms_multi_window_rank > 0, (
            f"dms_multi_window_rank: {self.dms_multi_window_rank} is not greater than 0"
        )
        assert self.dms_multi_window_score_scale > 0, (
            f"dms_multi_window_score_scale: {self.dms_multi_window_score_scale} is not greater than 0"
        )
        if self.dms_multi_window_enabled and not self.dms_multi_window_gate_only:
            assert self.dms_multi_window_scorer == "qk", (
                f"dms_multi_window_scorer: {self.dms_multi_window_scorer}: set it to qk, the only scorer"
            )
        if self.dms_multi_window_enabled:
            assert not self.dms_compression_hinge_enabled, (
                "multi-window eviction no longer supports the scheduled compression hinge; "
                "set dms_compression_hinge_enabled=False and use "
                "dms_memory_reads_loss_weight > 0"
            )
            assert self.dms_memory_reads_loss_weight > 0, (
                "multi-window eviction requires dms_memory_reads_loss_weight > 0"
            )
        assert not (
            self.dms_compression_hinge_enabled
            and self.dms_memory_reads_loss_weight > 0
        ), (
            "eviction compression objectives are mutually exclusive: use "
            "dms_compression_hinge_enabled or dms_memory_reads_loss_weight > 0, "
            "not both"
        )
        assert (
            self.dms_compression_hinge_enabled
            or self.dms_memory_reads_loss_weight > 0
        ), (
            "no compression signal: enable dms_compression_hinge_enabled "
            "or set dms_memory_reads_loss_weight > 0"
        )
        assert self.dms_multi_window_initial_alpha_bias >= 0, (
            f"dms_multi_window_initial_alpha_bias: {self.dms_multi_window_initial_alpha_bias} is negative"
        )
        if dms_compile_limit is not None:
            setup_compile_limit_for_dms(compile_limit=dms_compile_limit)
        super().__init__(
            **kwargs,
        )

    def resolve_gate_only(self) -> None:
        """dms_multi_window_gate_only implies the key gate and has requirements; the model
        resolves it again because from_pretrained sets its keyword arguments after __init__."""
        if self.dms_multi_window_gate_only:
            assert self.dms_multi_window_enabled, "dms_multi_window_gate_only needs dms_multi_window_enabled"
            # a one-shot start's saved config can name a scorer it never built
            self.dms_multi_window_scorer = None
            self.dms_multi_window_key_gate = True
