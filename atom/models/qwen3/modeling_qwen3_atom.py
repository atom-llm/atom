# Adapted from https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3/modeling_qwen3.py

# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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

"""Qwen3 model with learned KV eviction."""

import functools

import torch
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from atom.attention import compute_multi_window_scorer_features, dms_attention, tree_attention
from atom.attention_prefill import resumed_prefill_key_mask
from atom.cache import AtomCache
from atom.cache_multi_window import gate_only_log_retention
from atom.chunked_training import (
    COMPILED_RETENTION,
    ChunkedLayerInput,
    ChunkedLayerResult,
    ChunkedModelInput,
    ChunkMemoryReadCounts,
    build_carry_candidates,
    carried_scorer_surrogate,
    chunked_dms_attention,
    compute_carried_log_retention_grid,
    compute_chunk_memory_read_counts,
    compute_inchunk_log_retention,
    eval_rule_bias,
    finalize_chunked_layer_results,
    held_retention_grid,
    packed_carried_grid,
    scorer_query_accumulators,
    sweep_layer_boundary,
)
from atom.core import (
    AtomBaseModelOutputWithPastAndCR,
    AtomCausalLMOutputWithPastAndCR,
    AtomTrainingStateAux,
    compute_dms_memory_reads_loss,
    compute_dms_simulated_memory_reads,
    dms_run_decoder_layers,
    post_process_attention_output,
    prepare_attention_input,
)
from atom.logging import get_logger
from torch import nn
from transformers.generation import GenerationMixin
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

from .configuration_qwen3_atom import Qwen3ConfigAtom

logger = get_logger("Qwen3ForCausalLMAtom")


class Qwen3AttentionAtom(Qwen3Attention):
    """Multi-headed attention from 'Attention Is All You Need' paper."""

    def __init__(self, config: Qwen3ConfigAtom, layer_idx: int):
        """Initialize the Qwen3AttentionAtom model."""
        super().__init__(config=config, layer_idx=layer_idx)
        self.dms_alpha_scale = config.dms_alpha_scale
        self.dms_initial_alpha_offset = config.dms_initial_alpha_offset
        self.dms_window_size = config.dms_window_size
        self.dms_disable_eviction = config.dms_disable_eviction
        self.dms_compression_hinge_enabled = config.dms_compression_hinge_enabled
        self.dms_multi_window_enabled = config.dms_multi_window_enabled
        self.dms_multi_window_initial_alpha_bias = (
            config.dms_multi_window_initial_alpha_bias
        )
        self.dms_multi_window_score_scale = config.dms_multi_window_score_scale
        config.resolve_gate_only()
        self.dms_multi_window_key_gate = config.dms_multi_window_key_gate
        self.dms_multi_window_gate_only = config.dms_multi_window_gate_only

        self.num_key_value_heads = config.num_key_value_heads

        self.dms_tau = config.dms_tau

        self.dms_proj_alpha_norm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.dms_proj_alpha = nn.Linear(
            config.hidden_size, self.num_key_value_heads, bias=config.attention_bias
        )

        self.dms_multi_window_qk_scorer = None
        if self.dms_multi_window_enabled and not self.dms_multi_window_gate_only:
            # zero init keeps the start dense: raw score 0 -> keep logit = bias
            self.dms_multi_window_qk_scorer = nn.Parameter(
                torch.zeros(self.num_key_value_heads, self.head_dim, self.head_dim)
            )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        pre_attn_norm_hidden_states: torch.Tensor,
        post_attn_norm_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: AtomCache | None = None,
        cache_position: torch.LongTensor | None = None,
        dms_state: AtomTrainingStateAux = None,
        dms_read_metrics_enabled: bool = True,
        dms_read_metrics_grad_enabled: bool = True,
        dms_chunked_layer: ChunkedLayerInput | None = None,
        dms_projections: tuple[torch.Tensor, ...] | None = None,
        dms_key_bias: torch.Tensor | None = None,
        dms_output_projection: bool = True,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """A modified version of the forward pass from the transformers Qwen3Attention model.

        The chunked path under chunked_training.layer_checkpoint
        (Qwen3DecoderLayerAtom.chunk_forward_layer_checkpoint) passes
        ``dms_projections`` (project's outputs) and ``dms_key_bias``
        (key_gate_bias, where chunked_key_gate) computed by the caller, and
        ``dms_output_projection`` False: the attention output is returned
        before o_proj."""
        if self.training:
            assert dms_state is not None, "dms_state is None in training mode"
        tree = isinstance(attention_mask, BlockMask)
        assert not tree or (dms_state is not None and dms_state.dms_teacher_mode), "a packed tree trains dense"
        assert (dms_projections is None and dms_output_projection) or dms_chunked_layer is not None, (
            "projections given by the caller and the output projection left out: the chunked path's"
        )
        (
            flash_attn_query_states,
            key_states,
            pre_rope_key_states,
            value_states,
            decisions,
            decision_logits,
        ) = dms_projections if dms_projections is not None else self.project(
            pre_attn_norm_hidden_states, post_attn_norm_hidden_states, position_embeddings, dms_state
        )

        if tree:
            # a shared prompt and its completions packed as one sequence (dense)
            attn_output = post_process_attention_output(
                attn_output=tree_attention(flash_attn_query_states, key_states, value_states, attention_mask, self.scaling),
                o_proj=self.o_proj,
            )
            return attn_output, decisions, decision_logits, None, None, None, None

        if dms_chunked_layer is not None:
            assert self.training, "chunked training is a train-mode path"
            chunk_start = dms_chunked_layer.chunk_start
            chunk_len = key_states.size(2)
            chunk_end = chunk_start + chunk_len
            assert chunk_len % self.dms_window_size == 0, (
                chunk_len,
                self.dms_window_size,
            )
            assert chunk_end <= dms_chunked_layer.global_seq_len
            is_final_chunk = dms_chunked_layer.is_final_chunk
            assert is_final_chunk == (
                chunk_end == dms_chunked_layer.global_seq_len
            )

            batch, kv_heads, _seq_len, head_dim = key_states.size()
            num_new = chunk_len // self.dms_window_size
            carried = dms_chunked_layer.carried
            if callable(carried):  # exact carry gradient: a layer's carry is built as it runs
                carried = carried(key_states, value_states)
            key_bias_kwargs = {}
            eval_inchunk = eval_grid = None
            assert dms_chunked_layer.eval_tau is None or (
                self.dms_multi_window_enabled and not dms_chunked_layer.force_dense
            ), "the evaluation rule's twin is a multi-window path"
            if dms_chunked_layer.force_dense:
                inchunk_log_retention = key_states.new_zeros(
                    (batch * kv_heads, chunk_len, num_new),
                    dtype=torch.float32,
                )
                carried_grid = (
                    key_states.new_zeros(
                        (batch * kv_heads, carried.capacity, num_new + 2),
                        dtype=torch.float32,
                    )
                    if carried is not None
                    else None
                )
            elif self.dms_multi_window_gate_only:
                # one-shot on the multi-window path: minus the gate's own close logit decides
                # a key at production and the grids hold that decision, so nothing is scored
                # and a carry needs no key_bias. Only crossing 0 of the noise is read (a window
                # of chunk_len draws one column).
                assert not dms_chunked_layer.carried_scorer_grad, "gate-only has no scorer"
                keep_logit = -decision_logits.float() * self.dms_tau
                inchunk_noise = dms_chunked_layer.noise.draws(
                    dms_chunked_layer.layer_idx, chunk_start, chunk_len, chunk_len, None
                )[0][..., 0]
                inchunk_log_retention = held_retention_grid(
                    gate_only_log_retention(keep_logit, self.dms_tau, inchunk_noise), num_new
                )
                carried_grid = None if carried is None else held_retention_grid(carried.log_retention, num_new + 2)
                if dms_chunked_layer.eval_tau is not None:
                    with torch.no_grad():
                        eval_inchunk = held_retention_grid(
                            gate_only_log_retention(keep_logit, dms_chunked_layer.eval_tau), num_new
                        )
                        if carried is not None:
                            assert carried.eval_log_retention is not None, (
                                "a hinge carry holds the evaluation rule's retention"
                            )
                            eval_grid = held_retention_grid(carried.eval_log_retention, num_new + 2)
            else:
                assert self.dms_multi_window_enabled, "chunked training: the mw arm or the dense control"
                query_by_kv_head = flash_attn_query_states.mean(dim=2).reshape(
                    batch,
                    kv_heads,
                    chunk_len,
                    head_dim,
                )
                key_features, decision_features = (
                    compute_multi_window_scorer_features(
                        {
                            "qk_key_states": key_states,
                            "query_states": query_by_kv_head,
                            "qk_scorer": self.dms_multi_window_qk_scorer,
                        }
                    )
                )
                # Hash draws, a pure function of their index: a whole-layer
                # activation checkpoint's recompute draws the same values (under
                # layer_checkpoint this part of the layer runs once).
                inchunk_noise, carried_noise = dms_chunked_layer.noise.draws(
                    dms_chunked_layer.layer_idx,
                    chunk_start,
                    chunk_len,
                    self.dms_window_size,
                    carried.orig_pos if carried is not None else None,
                )
                inchunk_fn, grid_fn = (
                    COMPILED_RETENTION
                    if dms_chunked_layer.compile_retention
                    else (compute_inchunk_log_retention, compute_carried_log_retention_grid)
                )
                key_bias_kwargs = {}
                if self.dms_multi_window_key_gate:
                    # the one-shot gate's key-side term as a keep logit, one scalar per
                    # key; a carried key keeps its production value (detached)
                    key_bias = self.key_gate_bias(pre_attn_norm_hidden_states) if dms_key_bias is None else dms_key_bias
                    key_bias_kwargs = {"key_bias": key_bias}
                    if carried is not None:
                        assert carried.key_bias is not None, "a key-gate carry holds key_bias"
                inchunk_log_retention = inchunk_fn(
                    key_features=key_features,
                    decision_features=decision_features,
                    window_size=self.dms_window_size,
                    initial_alpha_bias=self.dms_multi_window_initial_alpha_bias,
                    score_scale=self.dms_multi_window_score_scale,
                    tau=self.dms_tau,
                    noise=inchunk_noise,
                    **key_bias_kwargs,
                )
                assert inchunk_log_retention is not None
                eval_tau = dms_chunked_layer.eval_tau
                carried_grid = None
                if carried is not None:
                    assert eval_tau is None or carried.eval_log_retention is not None, (
                        "a hinge carry holds the evaluation rule's retention"
                    )
                    # the evaluation rule's twin (no noise, the inference temperature) on the
                    # same packing and products: the memory-reads hinge's value, never its gradient
                    carried_grid = packed_carried_grid(
                        grid_fn,
                        carried=carried,
                        decision_features=decision_features,
                        chunk_start=chunk_start,
                        window_size=self.dms_window_size,
                        initial_alpha_bias=self.dms_multi_window_initial_alpha_bias,
                        score_scale=self.dms_multi_window_score_scale,
                        tau=self.dms_tau,
                        global_seq_len=dms_chunked_layer.global_seq_len,
                        noise=carried_noise,
                        compiled=dms_chunked_layer.compile_retention,
                        eval_kwargs=None if eval_tau is None else dict(
                            tau=eval_tau,
                            seed_log_retention=carried.eval_log_retention,
                            seed_log_retention_prev=carried.eval_log_retention_prev,
                        ),
                        **({"key_bias": carried.key_bias} if key_bias_kwargs else {}),
                    )
                    if eval_tau is not None:
                        carried_grid, eval_grid = carried_grid
                if eval_tau is not None:
                    with torch.no_grad():
                        eval_inchunk = inchunk_fn(
                            key_features=key_features,
                            decision_features=decision_features,
                            window_size=self.dms_window_size,
                            initial_alpha_bias=self.dms_multi_window_initial_alpha_bias,
                            score_scale=self.dms_multi_window_score_scale,
                            tau=eval_tau,
                            noise=None,
                            **key_bias_kwargs,
                        )
                if dms_chunked_layer.carried_scorer_grad and carried is not None:
                    carried_grid = carried_grid + carried_scorer_surrogate(
                        carried, self.dms_multi_window_qk_scorer, num_new
                    )
            attention_kwargs = dict(
                chunk_start=chunk_start,
                window_size=self.dms_window_size,
                attn_scaling=self.scaling,
                sequence_validity=dms_chunked_layer.sequence_validity,
                train_attn_kwargs=kwargs.get("train_attn_kwargs", {}),
                attention_impl=dms_chunked_layer.attention_impl,
            )
            if dms_chunked_layer.eval_rule_forward:
                assert eval_inchunk is not None
                # the evaluation rule's attention (the inference cache's): the value, and
                # the gradient of the queries, keys and values; the eviction policy's
                # gradient is the noisy soft attention's over them held constant, a
                # zero-valued term
                soft = dms_chunked_layer.soft_backward and torch.is_grad_enabled()
                attn_output = chunked_dms_attention(
                    q_flash=flash_attn_query_states,
                    k_chunk=key_states,
                    v_chunk=value_states,
                    carried=carried,
                    inchunk_log_retention=eval_rule_bias(eval_inchunk),
                    carried_grid=None if eval_grid is None else eval_rule_bias(eval_grid),
                    soft_inchunk_log_retention=inchunk_log_retention if soft else None,
                    soft_carried_grid=carried_grid if soft else None,
                    **attention_kwargs,
                )
            else:
                attn_output = chunked_dms_attention(
                    q_flash=flash_attn_query_states,
                    k_chunk=key_states,
                    v_chunk=value_states,
                    carried=carried,
                    inchunk_log_retention=inchunk_log_retention,
                    carried_grid=carried_grid,
                    **attention_kwargs,
                )

            counts = eval_counts = None
            if dms_chunked_layer.noisy_reads:
                counts = compute_chunk_memory_read_counts(
                    carried=carried,
                    inchunk_log_retention=inchunk_log_retention,
                    carried_grid=carried_grid,
                    chunk_start=chunk_start,
                    window_size=self.dms_window_size,
                    sequence_validity=dms_chunked_layer.sequence_validity,
                )
            # a whole-layer activation checkpoint's recompute (inside the backward) rebuilds
            # only what the backward saved: the evaluation rule's counts are no-grad, never saved
            if eval_inchunk is not None and dms_chunked_layer.eval_reads and torch._C._current_graph_task_id() == -1:
                with torch.no_grad():
                    eval_counts = compute_chunk_memory_read_counts(
                        carried=carried,
                        inchunk_log_retention=eval_inchunk,
                        carried_grid=eval_grid,
                        chunk_start=chunk_start,
                        window_size=self.dms_window_size,
                        sequence_validity=dms_chunked_layer.sequence_validity,
                    )
            if counts is None:  # a sweep: its noisy reads feed nothing, a placeholder holds the counts' place
                counts = eval_counts if eval_counts is not None else ChunkMemoryReadCounts(
                    post_window_reads=key_states.new_zeros((batch, kv_heads), dtype=torch.float32),
                    local_interactions=key_states.new_zeros((batch,), dtype=torch.float32),
                    dense_interactions=key_states.new_zeros((batch,), dtype=torch.float32),
                )
            candidates = (
                build_carry_candidates(
                    carried=carried,
                    k_chunk=key_states,
                    v_chunk=value_states,
                    inchunk_log_retention=inchunk_log_retention,
                    carried_grid=carried_grid,
                    chunk_start=chunk_start,
                    window_size=self.dms_window_size,
                    sequence_validity=dms_chunked_layer.sequence_validity,
                    epsilon=dms_chunked_layer.epsilon,
                    detach=not dms_chunked_layer.grad_candidates,
                    concat_kv=dms_chunked_layer.candidate_kv,
                    memory_carry=dms_chunked_layer.eval_rule_forward,
                    scorer_accum=(
                        scorer_query_accumulators(
                            carried=carried,
                            query_features=query_by_kv_head,
                            inchunk_log_retention=inchunk_log_retention,
                            carried_grid=carried_grid,
                            chunk_start=chunk_start,
                            window_size=self.dms_window_size,
                            score_scale=self.dms_multi_window_score_scale,
                            tau=self.dms_tau,
                        )
                        if dms_chunked_layer.carried_scorer_grad
                        else None
                    ),
                    **key_bias_kwargs,
                    **(
                        {"eval_retention": (eval_inchunk, eval_grid)}
                        if eval_inchunk is not None
                        else {}
                    ),
                )
                if not is_final_chunk and not dms_chunked_layer.own_kv
                else None
            )
            layer_result = ChunkedLayerResult(
                counts=counts,
                candidates=candidates,
                eval_counts=eval_counts,
                own_kv=(
                    (key_states, value_states)
                    if dms_chunked_layer.own_kv or not (dms_chunked_layer.candidate_kv or is_final_chunk)
                    else None
                ),
            )
            if dms_output_projection:
                attn_output = post_process_attention_output(
                    attn_output=attn_output,
                    o_proj=self.o_proj,
                )
            return (
                attn_output,
                decisions,
                decision_logits,
                None,
                None,
                None,
                None,
                layer_result,
            )

        multi_window_params = None
        if (
            self.dms_multi_window_enabled
            and not self.dms_disable_eviction
            and not (dms_state is not None and dms_state.dms_teacher_mode)
        ):
            multi_window_noise = None
            if self.training:
                multi_window_noise = (
                    dms_state.multi_window_noise[self.layer_idx]
                    if dms_state.multi_window_noise is not None
                    else None
                )
                if pre_rope_key_states.size(2) > self.dms_window_size:
                    assert multi_window_noise is not None, (
                        "multi_window_noise is None when multi-window eviction training "
                        "uses sequences longer than the local window"
                    )
            batch, kv_heads, seq_len, head_dim = key_states.size()
            scorer_params = {"gate_only": True} if self.dms_multi_window_gate_only else {
                "qk_key_states": key_states,
                "query_states": flash_attn_query_states.mean(dim=2).reshape(
                    batch, kv_heads, seq_len, head_dim
                ),
                "qk_scorer": self.dms_multi_window_qk_scorer,
            }
            multi_window_params = {
                **scorer_params,
                "score_scale": self.dms_multi_window_score_scale,
                "initial_alpha_bias": self.dms_multi_window_initial_alpha_bias,
                "noise": multi_window_noise,
                "tau": (
                    self.dms_tau
                    if self.training or self.config.dms_multi_window_eval_tau is None
                    else self.config.dms_multi_window_eval_tau
                ),
                "memory_reads_loss_enabled": self.training
                and self.config.dms_memory_reads_loss_weight > 0,
            }
            if self.training and self.config.dms_memory_reads_hinge:
                multi_window_params["memory_reads_eval_tau"] = (
                    self.dms_tau
                    if self.config.dms_multi_window_eval_tau is None
                    else self.config.dms_multi_window_eval_tau
                )
            if self.dms_multi_window_gate_only:
                # the whole keep logit: minus the one-shot gate's own close logit
                multi_window_params["key_bias"] = -decision_logits.float() * (self.dms_tau if self.training else 1.0)
            elif self.dms_multi_window_key_gate:
                # the one-shot gate's key-side term as a keep logit (a positive
                # gate logit means evict), one scalar per key
                multi_window_params["key_bias"] = -(
                    self.dms_proj_alpha(self.dms_proj_alpha_norm(pre_attn_norm_hidden_states))
                    * self.dms_alpha_scale
                ).transpose(1, 2)

        (
            attn_output,
            multi_window_closed_values,
            multi_window_memory_reads_loss,
            multi_window_simulated_memory_reads,
            multi_window_simulated_attention_interactions,
        ) = dms_attention(
            new_q_flash=flash_attn_query_states,
            new_k=key_states,
            new_v=value_states,
            decisions=decisions,
            decision_logits=decision_logits,
            attention_mask=attention_mask,
            layer_idx=self.layer_idx,
            dms_cache=past_key_values,
            attn_scaling=self.scaling,
            window_size=self.dms_window_size,
            train_attn_kwargs=kwargs.get("train_attn_kwargs", {}),
            multi_window_params=multi_window_params,
            multi_window_read_metrics_enabled=dms_read_metrics_enabled,
            multi_window_read_metrics_grad_enabled=dms_read_metrics_grad_enabled,
        )

        attn_output = post_process_attention_output(
            attn_output=attn_output,
            o_proj=self.o_proj,
        )

        return (
            attn_output,
            decisions,
            decision_logits,
            multi_window_closed_values,
            multi_window_memory_reads_loss,
            multi_window_simulated_memory_reads,
            multi_window_simulated_attention_interactions,
        )

    def project(
        self,
        pre_attn_norm_hidden_states: torch.Tensor,
        post_attn_norm_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        dms_state: AtomTrainingStateAux | None,
    ) -> tuple[torch.Tensor, ...]:
        """The layer's projections (prepare_attention_input): queries, keys,
        pre-RoPE keys, values, the gate's decisions and decision logits."""
        return prepare_attention_input(
            pre_attn_norm_hidden_states=pre_attn_norm_hidden_states,
            post_attn_norm_hidden_states=post_attn_norm_hidden_states,
            q_proj_fn=self.q_proj,
            k_proj_fn=self.k_proj,
            v_proj_fn=self.v_proj,
            q_norm_fn=self.q_norm,
            k_norm_fn=self.k_norm,
            head_dim=self.head_dim,
            cos=position_embeddings[0],
            sin=position_embeddings[1],
            dms_proj_alpha_norm_fn=self.dms_proj_alpha_norm,
            dms_proj_alpha_fn=self.dms_proj_alpha,
            dms_decision_scale=self.dms_alpha_scale,
            dms_initial_decision_offset=self.dms_initial_alpha_offset,
            dms_training=self.training,
            dms_disable_eviction=self.dms_disable_eviction,
            dms_tau=self.dms_tau,
            apply_rotary_pos_emb_fn=apply_rotary_pos_emb,
            dms_teacher_mode=(dms_state is not None and dms_state.dms_teacher_mode),
            dms_noise=(
                # gate-only draws from the multi-window noise; decision_logits stays noise-free
                torch.zeros_like(dms_state.noise[self.layer_idx])
                if self.dms_multi_window_gate_only
                else dms_state.noise[self.layer_idx]
            )
            if (dms_state is not None and dms_state.noise is not None)
            else None,
        )

    def key_gate_bias(self, pre_attn_norm_hidden_states: torch.Tensor) -> torch.Tensor:
        """The one-shot gate's key-side term as a keep logit (a positive gate
        logit means evict), one scalar per key: [batch, kv_heads, seq]."""
        return -(
            self.dms_proj_alpha(self.dms_proj_alpha_norm(pre_attn_norm_hidden_states))
            * self.dms_alpha_scale
        ).transpose(1, 2)

    def chunked_key_gate(self, dms_chunked_layer: ChunkedLayerInput) -> bool:
        """Whether the chunked path reads key_gate_bias: the multi-window
        scorer's path (not the dense control, not gate-only) with the key gate."""
        return (
            not dms_chunked_layer.force_dense
            and not self.dms_multi_window_gate_only
            and self.dms_multi_window_key_gate
        )


class Qwen3DecoderLayerAtom(GradientCheckpointingLayer):
    """A modified version of the transformers Qwen3DecoderLayer model."""

    def __init__(self, config: Qwen3ConfigAtom, layer_idx: int):
        """Initialize the Qwen3DecoderLayerAtom model."""
        super().__init__()
        self.dms_window_size = config.dms_window_size
        self.dms_memory_reads_loss_weight = config.dms_memory_reads_loss_weight
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3AttentionAtom(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention_type = config.layer_types[layer_idx]

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: AtomCache | None = None,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor]
        | None = None,  # necessary, but kept here for BC
        dms_state: AtomTrainingStateAux | None = None,
        dms_simulated_memory_reads_enabled: bool = True,
        dms_chunked_layer: ChunkedLayerInput | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """A modified version of the forward pass from the transformers Qwen3DecoderLayer model."""
        if dms_chunked_layer is not None and dms_chunked_layer.layer_checkpoint:
            return self.chunk_forward_layer_checkpoint(
                hidden_states, position_embeddings, dms_state, dms_chunked_layer, **kwargs
            )
        residual = hidden_states
        # Self Attention
        pre_attn_norm_hidden_states = hidden_states
        post_attn_norm_hidden_states = self.input_layernorm(hidden_states)
        attention_outputs = self.self_attn(
            pre_attn_norm_hidden_states=pre_attn_norm_hidden_states,
            post_attn_norm_hidden_states=post_attn_norm_hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            dms_state=dms_state,
            dms_read_metrics_enabled=dms_simulated_memory_reads_enabled,
            dms_read_metrics_grad_enabled=False,
            dms_chunked_layer=dms_chunked_layer,
            **kwargs,
        )
        (
            hidden_states,
            decisions,
            decision_logits,
            multi_window_closed_values,
            multi_window_memory_reads_loss,
            multi_window_simulated_memory_reads,
            multi_window_simulated_attention_interactions,
        ) = attention_outputs[:7]
        chunked_layer_result = (
            attention_outputs[7] if dms_chunked_layer is not None else None
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        if dms_chunked_layer is not None:
            assert chunked_layer_result is not None
            return hidden_states, chunked_layer_result

        if self.training and dms_state is not None and not dms_state.dms_teacher_mode:
            assert dms_state.kv_cache_shape[1:] == decisions.shape, (
                f"dms_state.kv_cache_shape[1:]: {dms_state.kv_cache_shape[1:]} != decisions.shape: {decisions.shape}"
            )
            if dms_state.right_padding_size > 0:
                decisions = decisions[:, :, : -dms_state.right_padding_size]
                decision_logits = decision_logits[:, :, : -dms_state.right_padding_size]
                if multi_window_closed_values is not None:
                    multi_window_closed_values = multi_window_closed_values[
                        :, :, : -dms_state.right_padding_size
                    ]
                    if (
                        multi_window_memory_reads_loss is not None
                        or self.dms_memory_reads_loss_weight > 0
                        or dms_simulated_memory_reads_enabled
                    ):
                        raise NotImplementedError(
                            "multi-window memory-read loss and simulated attention metrics "
                            "are not supported with right padding"
                        )
            if multi_window_closed_values is None:
                dms_frac_closed = decisions.float().mean(dim=(1, 2))
                if self.dms_memory_reads_loss_weight > 0:
                    dms_memory_reads_loss = compute_dms_memory_reads_loss(
                        decisions=decisions,
                        window_size=self.dms_window_size,
                    )
                    if self.self_attn.config.dms_memory_reads_hinge:
                        # the value is the evaluation rule's reads (the gate without noise
                        # closes iff its logit is positive), the gradient the noisy decisions'
                        assert dms_state.right_padding_size == 0, (
                            "dms_memory_reads_hinge needs unpadded rows"
                        )
                        noise = dms_state.noise[self.self_attn.layer_idx].to(decision_logits.device).float()
                        eval_reads = compute_dms_memory_reads_loss(
                            decisions=(decision_logits.float() * self.self_attn.dms_tau > noise).float(),
                            window_size=self.dms_window_size,
                        )
                        dms_memory_reads_loss = dms_memory_reads_loss + (
                            eval_reads - dms_memory_reads_loss
                        ).detach()
                else:
                    dms_memory_reads_loss = None
                if dms_simulated_memory_reads_enabled:
                    (
                        dms_simulated_memory_reads,
                        dms_simulated_attention_interactions,
                    ) = compute_dms_simulated_memory_reads(
                        decisions=decisions.detach(),
                        window_size=self.dms_window_size,
                    )
                else:
                    dms_simulated_memory_reads = None
                    dms_simulated_attention_interactions = None
            else:
                dms_frac_closed = multi_window_closed_values.float().mean(dim=(1, 2))
                if self.dms_memory_reads_loss_weight > 0:
                    assert multi_window_memory_reads_loss is not None, (
                        "multi_window_memory_reads_loss is None when "
                        "dms_memory_reads_loss_weight > 0"
                    )
                    dms_memory_reads_loss = multi_window_memory_reads_loss
                else:
                    dms_memory_reads_loss = None
                if dms_simulated_memory_reads_enabled:
                    dms_simulated_memory_reads = multi_window_simulated_memory_reads
                    dms_simulated_attention_interactions = (
                        multi_window_simulated_attention_interactions
                    )
                else:
                    dms_simulated_memory_reads = None
                    dms_simulated_attention_interactions = None
        else:
            dms_frac_closed = None
            dms_memory_reads_loss = None
            dms_simulated_memory_reads = None
            dms_simulated_attention_interactions = None

        return (
            hidden_states,
            dms_frac_closed,
            dms_memory_reads_loss,
            dms_simulated_memory_reads,
            dms_simulated_attention_interactions,
        )

    def chunk_forward_layer_checkpoint(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        dms_state: AtomTrainingStateAux,
        dms_chunked_layer: ChunkedLayerInput,
        **kwargs,
    ) -> tuple[torch.Tensor, ChunkedLayerResult]:
        """The chunked path under chunked_training.layer_checkpoint: the
        layer checkpointed inside instead of around it. Two parts run again
        in the backward (torch.utils.checkpoint, non-reentrant): the input
        norm with the projections (and the key gate's, chunked_key_gate), and
        the output projection with the residuals, the post-attention norm and
        the MLP. The carry, the noise, the retention, the attention, the read
        counts and the candidates between them run once and keep what their
        backward reads. The same operations on the same values as the
        layer's forward, so the same outputs and gradients."""
        attention = self.self_attn
        key_gate = attention.chunked_key_gate(dms_chunked_layer)

        def projections(hidden):
            projected = attention.project(hidden, self.input_layernorm(hidden), position_embeddings, dms_state)
            return projected, attention.key_gate_bias(hidden) if key_gate else None

        def output(attn_output, residual):
            hidden = residual + post_process_attention_output(attn_output=attn_output, o_proj=attention.o_proj)
            return hidden + self.mlp(self.post_attention_layernorm(hidden))

        if torch.is_grad_enabled():
            run = functools.partial(checkpoint, use_reentrant=False)
        else:
            run = lambda fn, *args: fn(*args)  # noqa: E731
        projected, key_bias = run(projections, hidden_states)
        attention_outputs = attention(
            pre_attn_norm_hidden_states=None,
            post_attn_norm_hidden_states=None,
            attention_mask=None,
            position_embeddings=position_embeddings,
            dms_state=dms_state,
            dms_chunked_layer=dms_chunked_layer,
            dms_projections=projected,
            dms_key_bias=key_bias,
            dms_output_projection=False,
            **kwargs,
        )
        return run(output, attention_outputs[0], hidden_states), attention_outputs[7]


class Qwen3PreTrainedModelAtom(PreTrainedModel):
    """A modified version of the transformers Qwen3PreTrainedModel model."""

    config: Qwen3ConfigAtom
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayerAtom"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3DecoderLayerAtom,
        "attentions": Qwen3AttentionAtom,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3AttentionAtom) and module.dms_multi_window_qk_scorer is not None:
            nn.init.zeros_(module.dms_multi_window_qk_scorer)


class Qwen3ModelAtom(Qwen3PreTrainedModelAtom):
    """A modified version of the transformers Qwen3Model model."""

    def __init__(self, config: Qwen3ConfigAtom):
        """Initialize the Qwen3ModelAtom model."""
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayerAtom(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: AtomCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        dms_state: AtomTrainingStateAux = None,
        dms_chunked_train: ChunkedModelInput | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> AtomBaseModelOutputWithPastAndCR:
        """A modified version of the forward pass from the transformers Qwen3Model model."""
        if self.training:
            assert dms_state is not None
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        assert past_key_values is None or isinstance(past_key_values, AtomCache), (
            f"past_key_values is not a AtomCache: {type(past_key_values)}"
        )

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # The chunked path owns causal/validity masking inside FlexAttention;
        # do not build an O(chunk^2) Transformers mask that no layer reads.
        if dms_chunked_train is not None:
            assert self.training
            assert past_key_values is None
            assert not use_cache
            causal_mask_mapping = {"full_attention": None}
        # It may already have been prepared by e.g. `generate`.
        elif isinstance(causal_mask_mapping := attention_mask, dict):
            pass
        elif (
            past_key_values is not None
            and inputs_embeds.shape[1] > 1
            and past_key_values.get_seq_length() > 0
        ):
            # resumed prefill chunk (atom.attention_prefill.prefill_in_chunks)
            if self.has_sliding_layers:
                raise NotImplementedError("chunked prefill over sliding layers")
            causal_mask_mapping = {
                "full_attention": resumed_prefill_key_mask(
                    attention_mask, inputs_embeds.shape[1], past_key_values.get_seq_length()
                )
            }
        else:
            # Prepare mask arguments
            # transformers 5.x signature (renamed inputs_embeds, no cache_position)
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = (
                    create_sliding_window_causal_mask(**mask_kwargs)
                )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        if dms_chunked_train is not None:
            chunk_start = dms_chunked_train.chunk_start
            chunk_len = hidden_states.size(1)
            is_final_chunk = (
                chunk_start + chunk_len == dms_chunked_train.global_seq_len
            )
            if dms_chunked_train.carried_states is None:
                assert chunk_start == 0
                carried_states = [None] * len(self.layers)
            else:
                assert len(dms_chunked_train.carried_states) == len(self.layers)
                carried_states = dms_chunked_train.carried_states
            layer_results = []
            for layer_idx, (decoder_layer, carried) in enumerate(
                zip(self.layers, carried_states)
            ):
                layer_input = ChunkedLayerInput(
                    carried=carried,
                    noise=dms_chunked_train.noise,
                    layer_idx=layer_idx,
                    chunk_start=chunk_start,
                    global_seq_len=dms_chunked_train.global_seq_len,
                    sequence_validity=dms_chunked_train.sequence_validity,
                    epsilon=dms_chunked_train.epsilon,
                    force_dense=dms_chunked_train.force_dense,
                    is_final_chunk=is_final_chunk,
                    attention_impl=dms_chunked_train.attention_impl,
                    compile_retention=dms_chunked_train.compile_retention,
                    carried_scorer_grad=dms_chunked_train.carried_scorer_grad,
                    eval_tau=dms_chunked_train.eval_tau,
                    own_kv=dms_chunked_train.own_kv,
                    grad_candidates=dms_chunked_train.exact_pass in ("reverse", "graph"),
                    candidate_kv=dms_chunked_train.exact_pass != "reverse",
                    eval_rule_forward=dms_chunked_train.eval_rule_forward,
                    soft_backward=dms_chunked_train.exact_pass != "sweep",
                    noisy_reads=dms_chunked_train.exact_pass != "sweep",
                    eval_reads=dms_chunked_train.eval_reads,
                    layer_checkpoint=dms_chunked_train.layer_checkpoint,
                )
                hidden_states, layer_result = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    dms_state=dms_state,
                    dms_chunked_layer=layer_input,
                    **kwargs,
                )
                if dms_chunked_train.exact_pass == "sweep":
                    # nothing backpropagates through a sweep: each layer's graph and
                    # entering carry go as the layer ends
                    carried = layer_input = None
                    hidden_states = hidden_states.detach().requires_grad_(hidden_states.requires_grad)
                    sweep_layer_boundary(
                        layer_result, chunk_len, dms_chunked_train.bucket_size, dms_chunked_train.sweep_dropped_kv
                    )
                layer_results.append(layer_result)
            boundary = finalize_chunked_layer_results(
                layer_results=layer_results,
                full_dense_interactions=dms_chunked_train.full_dense_interactions,
                next_chunk_len=chunk_len,
                bucket_size=dms_chunked_train.bucket_size,
                append_only=dms_chunked_train.force_dense,
                exact_pass=dms_chunked_train.exact_pass,
                row_reads=dms_chunked_train.memory_reads_hinge_active is not None,
            )
            if dms_chunked_train.memory_reads_hinge_active is not None:
                # the hinge's gradient: row r's noisy reads where its evaluation-rule
                # reads exceed the target, nothing elsewhere
                hinge_active = dms_chunked_train.memory_reads_hinge_active
                if callable(hinge_active):
                    # a row's last chunk completes the row's evaluation-rule reads
                    hinge_active = hinge_active(boundary.eval_row_memory_reads_loss)
                dms_memory_reads_loss = (
                    boundary.row_memory_reads_loss
                    * hinge_active.to(boundary.row_memory_reads_loss)
                )
            else:
                dms_memory_reads_loss = boundary.memory_reads_loss.expand(
                    hidden_states.size(0)
                )
            dms_frac_closed = (
                boundary.boundary_closed_frac.expand(hidden_states.size(0))
                if boundary.boundary_closed_frac is not None
                else hidden_states.new_zeros(
                    hidden_states.size(0), dtype=torch.float32
                )
            )
            dms_simulated_memory_reads = None
            dms_simulated_attention_interactions = None
        else:
            (
                hidden_states,
                dms_frac_closed,
                dms_memory_reads_loss,
                dms_simulated_memory_reads,
                dms_simulated_attention_interactions,
            ) = dms_run_decoder_layers(
                decoder_layers=self.layers[: self.config.num_hidden_layers],
                hidden_states=hidden_states,
                attention_mask=causal_mask_mapping["full_attention"],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                dms_state=dms_state,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        # get_cr() synchronizes with the device; query the cache explicitly when
        # a compression ratio is needed instead of paying the sync every step
        return AtomBaseModelOutputWithPastAndCR(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            cr=None,
            dms_frac_closed=dms_frac_closed,
            dms_memory_reads_loss=dms_memory_reads_loss,
            dms_simulated_memory_reads=dms_simulated_memory_reads,
            dms_simulated_attention_interactions=dms_simulated_attention_interactions,
            dms_chunked_carry=(
                boundary.carried_states if dms_chunked_train is not None else None
            ),
            dms_chunked_own_kv=(
                [result.own_kv for result in layer_results]
                if dms_chunked_train is not None
                and (dms_chunked_train.own_kv or dms_chunked_train.exact_pass == "reverse")
                else None
            ),
            dms_chunked_candidates=(
                boundary.candidates if dms_chunked_train is not None else None
            ),
            dms_chunked_dense_interactions=(
                boundary.dense_interactions if dms_chunked_train is not None else None
            ),
            dms_chunked_active_interactions=(
                boundary.active_interactions if dms_chunked_train is not None else None
            ),
            dms_chunked_interaction_normalizer=(
                boundary.interaction_normalizer
                if dms_chunked_train is not None
                else None
            ),
            dms_chunked_boundary_closed_frac=(
                boundary.boundary_closed_frac
                if dms_chunked_train is not None
                else None
            ),
            dms_chunked_boundary_selected=(
                boundary.boundary_selected
                if dms_chunked_train is not None
                else None
            ),
            dms_chunked_boundary_valid=(
                boundary.boundary_valid
                if dms_chunked_train is not None
                else None
            ),
            dms_chunked_eval_memory_reads_loss=(
                boundary.eval_row_memory_reads_loss
                if dms_chunked_train is not None
                else None
            ),
        )


class Qwen3ForCausalLMAtom(Qwen3PreTrainedModelAtom, GenerationMixin):
    """A modified version of the transformers Qwen3ForCausalLM model."""

    # transformers 5.x dict form (target -> source, applied when
    # config.tie_word_embeddings)
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config: Qwen3ConfigAtom):
        """Initialize the Qwen3ForCausalLMAtom model."""
        super().__init__(config)
        self.model = Qwen3ModelAtom(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_cache(
        self,
        preallocate_for_tokens: int | None = None,
        max_context_length: int | None = None,
    ):
        """Get the eviction cache for inference.

        `max_context_length` (default: the trained max_position_embeddings)
        counts original token positions, not compressed KV slots; raise it
        deliberately to decode beyond the trained horizon."""
        if preallocate_for_tokens is None:
            preallocate_for_tokens = self.config.dms_preallocate_for_tokens
        if max_context_length is None:
            max_context_length = self.config.max_position_embeddings
        multi_window = None
        if self.config.dms_multi_window_enabled and not self.config.dms_disable_eviction:
            # qk scorer features are the post-RoPE keys / F q, both head_dim wide
            multi_window = {
                "multi_window_rank": self.config.head_dim,
                "multi_window_score_scale": self.config.dms_multi_window_score_scale,
                "multi_window_initial_alpha_bias": self.config.dms_multi_window_initial_alpha_bias,
                "tau": (
                    self.config.dms_tau
                    if self.config.dms_multi_window_eval_tau is None
                    else self.config.dms_multi_window_eval_tau
                ),
                "multi_window_key_gate": self.config.dms_multi_window_key_gate,
                "multi_window_gate_only": self.config.dms_multi_window_gate_only,
            }
        return AtomCache(
            dms_window_size=self.config.dms_window_size,
            max_context_length=max_context_length,
            accommodate_min_initial_context_length=preallocate_for_tokens,
            disable_eviction=self.config.dms_disable_eviction,
            block_size=self.config.dms_paged_attention_block_size,
            multi_window=multi_window,
        )

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: AtomCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        dms_state: AtomTrainingStateAux = None,
        dms_chunked_train: ChunkedModelInput | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> AtomCausalLMOutputWithPastAndCR:
        """A modified version of the forward pass from the transformers Qwen3ForCausalLM model."""
        if self.training:
            assert dms_state is not None, "dms_state is None in training mode"
        if (not self.training) and (
            (use_cache and past_key_values is None)
            or not isinstance(past_key_values, AtomCache)
        ):
            if past_key_values is not None:
                logger.warning(
                    f"past_key_values is of type {type(past_key_values)}, it will be replaced with an empty AtomCache!"
                )
            past_key_values = self.get_cache()

        outputs: AtomBaseModelOutputWithPastAndCR = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            dms_state=dms_state,
            dms_chunked_train=dms_chunked_train,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
        )

        dms_frac_closed: torch.Tensor | None = outputs.dms_frac_closed
        dms_memory_reads_loss: torch.Tensor | None = outputs.dms_memory_reads_loss
        dms_simulated_memory_reads: torch.Tensor | None = (
            outputs.dms_simulated_memory_reads
        )
        dms_simulated_attention_interactions: torch.Tensor | None = (
            outputs.dms_simulated_attention_interactions
        )
        dms_cr = None

        if dms_state is not None and dms_state.target_frac_to_close is not None:
            assert self.training, (
                "dms_state.target_frac_to_close is only supported in training mode"
            )
            assert dms_frac_closed is not None, (
                "dms_frac_closed is None during training"
            )
            if self.config.dms_memory_reads_loss_weight > 0:
                assert dms_memory_reads_loss is not None, (
                    "dms_memory_reads_loss is None when dms_memory_reads_loss_weight > 0"
                )
                # chunked extend: a row's hinge needs its whole-row reads, so the trainer
                # gates each row (memory_reads_hinge_active) and the term here stays linear
                if self.config.dms_memory_reads_hinge and dms_chunked_train is None:
                    # one-sided per row at the scheduled reads fraction 1 / target_cr; relu, not
                    # clamp: a row exactly at the target (a dense evaluation rule at a dense
                    # target) must pass no gradient, and clamp passes it at the boundary
                    target_reads = 1.0 - dms_state.target_frac_to_close
                    dms_loss = (
                        self.config.dms_memory_reads_loss_weight
                        * torch.relu(dms_memory_reads_loss - target_reads).mean()
                    )
                else:
                    dms_loss = (
                        self.config.dms_memory_reads_loss_weight
                        * dms_memory_reads_loss.mean()
                    )
            else:
                assert self.config.dms_compression_hinge_enabled, (
                    "no compression signal: enable dms_compression_hinge_enabled "
                    "or set dms_memory_reads_loss_weight > 0"
                )
                dms_loss = torch.clamp(
                    dms_state.target_frac_to_close - dms_frac_closed, min=0.0
                ).mean()
            dms_frac_open = 1 - dms_frac_closed.detach().mean()
            dms_cr = 1 / torch.clamp(dms_frac_open, min=1e-6)
        else:
            assert (not self.training) or dms_state.dms_teacher_mode, (
                "dms_state.target_frac_to_close is required in training mode"
            )
            dms_loss = None

        return AtomCausalLMOutputWithPastAndCR(
            loss=loss,
            dms_loss=dms_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cr=dms_cr,
            dms_frac_closed=dms_frac_closed.detach().mean()
            if dms_frac_closed is not None
            else None,
            dms_memory_reads_loss=dms_memory_reads_loss.detach().mean()
            if dms_memory_reads_loss is not None
            else None,
            dms_simulated_memory_reads=dms_simulated_memory_reads.detach().mean()
            if dms_simulated_memory_reads is not None
            else None,
            dms_simulated_attention_interactions=(
                dms_simulated_attention_interactions.detach().mean()
            )
            if dms_simulated_attention_interactions is not None
            else None,
            dms_chunked_carry=outputs.dms_chunked_carry,
            dms_chunked_own_kv=outputs.dms_chunked_own_kv,
            dms_chunked_candidates=outputs.dms_chunked_candidates,
            dms_chunked_dense_interactions=(
                outputs.dms_chunked_dense_interactions.detach()
                if outputs.dms_chunked_dense_interactions is not None
                else None
            ),
            dms_chunked_active_interactions=(
                outputs.dms_chunked_active_interactions.detach()
                if outputs.dms_chunked_active_interactions is not None
                else None
            ),
            dms_chunked_interaction_normalizer=(
                outputs.dms_chunked_interaction_normalizer
            ),
            dms_chunked_boundary_closed_frac=(
                outputs.dms_chunked_boundary_closed_frac.detach()
                if outputs.dms_chunked_boundary_closed_frac is not None
                else None
            ),
            dms_chunked_boundary_selected=(
                outputs.dms_chunked_boundary_selected.detach()
                if outputs.dms_chunked_boundary_selected is not None
                else None
            ),
            dms_chunked_boundary_valid=(
                outputs.dms_chunked_boundary_valid.detach()
                if outputs.dms_chunked_boundary_valid is not None
                else None
            ),
            dms_chunked_eval_memory_reads_loss=outputs.dms_chunked_eval_memory_reads_loss,
        )


class Qwen3ForSequenceClassificationAtom(
    GenericForSequenceClassification, Qwen3PreTrainedModelAtom
):
    """Qwen3 model for sequence classification with eviction."""


class Qwen3ForTokenClassificationAtom(
    GenericForTokenClassification, Qwen3PreTrainedModelAtom
):
    """Qwen3 model for token classification with eviction."""


class Qwen3ForQuestionAnsweringAtom(
    GenericForQuestionAnswering, Qwen3PreTrainedModelAtom
):
    """Qwen3 model for question answering with eviction."""

    base_model_prefix = (
        "transformer"  # For BC, where `transformer` was used instead of `model`
    )


__all__ = [
    "Qwen3ForCausalLMAtom",
    "Qwen3ForQuestionAnsweringAtom",
    "Qwen3ForSequenceClassificationAtom",
    "Qwen3ForTokenClassificationAtom",
    "Qwen3ModelAtom",
    "Qwen3PreTrainedModelAtom",
]
