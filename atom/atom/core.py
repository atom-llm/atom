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

"""Eviction core operations: attention I/O, gating, output types, the decoder layer loop, and training state."""

import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from atom.cache import Mode
from atom.logging import get_logger

logger = get_logger("AtomCore")


# =============================================================================
# Setup utilities
# =============================================================================


def setup_compile_limit_for_dms(compile_limit: int = 72):
    """Raise the torch.compile cache size limit for eviction layer compilation to
    ``compile_limit``. The largest limit a process asked for stands: a config
    built later with a smaller one (a default-constructed config beside the
    run's) does not lower it."""
    # we want to compile the prepare_attention_input and post_process_attention_output functions
    # for each layer
    if torch._dynamo.config.cache_size_limit < compile_limit:
        logger.info(f"Setting up compile limit for eviction to {compile_limit}")
        torch._dynamo.config.cache_size_limit = compile_limit
    # dynamo's accumulated limit (default 256) also caps one function's entries: a
    # per-function limit above it would never take effect
    if torch._dynamo.config.accumulated_recompile_limit < compile_limit:
        torch._dynamo.config.accumulated_recompile_limit = compile_limit


def drop_removed_config_keys(kwargs: dict) -> None:
    """Remove options the eviction configs no longer have from saved-config or
    training-config kwargs, in place. The gate is always its own projection,
    per head: a config asking for anything else fails. The other keys had no
    effect at their saved values and are dropped."""
    assert kwargs.pop("dms_separate_alpha", True), "the query-channel gate (dms_separate_alpha false) was removed"
    assert kwargs.pop("dms_alpha_per", "head") == "head", "per-layer gates (dms_alpha_per layer) were removed"
    assert kwargs.pop("dms_beacon_ratio", None) is None, "the Activation Beacon baseline was removed"
    for key in ("dms_manual_inference_mode", "dms_chunked_prefill", "dms_noise_fp32", "dms_beacon_chunk_size"):
        kwargs.pop(key, None)


# =============================================================================
# Training state
# =============================================================================


@dataclass
class AtomTrainingStateAux:
    """Auxiliary state information for eviction training.

    Attributes:
        dms_teacher_mode: Whether the model is in teacher mode.
        target_frac_to_close: Target fraction of eviction key-value pairs to evict.
        current_step: Current training step.
        grad_acc_step: Gradient accumulation step.
        process_index: Index of the current process in distributed training.
        noise: Tensor of noise values per layer (shape: [num_layers, ...]).
        right_padding_size: Right padding size per batch item (shape: [batch_size]).
        kv_cache_shape: Shape tuple for KV cache (num_layers, batch_size, num_kv_heads, seq_length).
        multi_window_noise: Tensor of multi-window noise values per layer
            (shape: [num_layers, batch_size, num_kv_heads, seq_length, num_windows]).
    """

    dms_teacher_mode: bool
    target_frac_to_close: float | None
    current_step: int
    grad_acc_step: int
    process_index: int
    noise: torch.Tensor | None
    right_padding_size: int
    kv_cache_shape: tuple[
        int, int, int, int
    ]  # num_layers, batch_size, num_kv_heads, seq_length
    multi_window_noise: torch.Tensor | None = None
    # Stable dataset identities for the batch.  When present, fidelity/extend
    # noise is keyed by these IDs rather than rank or accumulation-slot
    # coordinates, so the same sample receives the same draw under different
    # data-parallel topologies.
    sample_ids: tuple[int, ...] | None = None


# =============================================================================
# Output dataclasses
# =============================================================================


@dataclass
class AtomChunkedOutputs:
    """Extend-stage chunk training: trainer-local values returned by the
    flag-gated Qwen path; they are never module buffers/checkpoint state."""

    dms_chunked_carry: list[Any] | None = None
    dms_chunked_dense_interactions: torch.Tensor | None = None
    dms_chunked_active_interactions: torch.Tensor | None = None
    dms_chunked_interaction_normalizer: int | None = None
    dms_chunked_boundary_closed_frac: torch.Tensor | None = None
    dms_chunked_boundary_selected: torch.Tensor | None = None
    dms_chunked_boundary_valid: torch.Tensor | None = None
    # memory-reads hinge: [batch] evaluation-rule reads share of the chunk
    dms_chunked_eval_memory_reads_loss: torch.Tensor | None = None
    # reverse recompute: per layer, the chunk's own (keys, values) with graph
    dms_chunked_own_kv: list[Any] | None = None
    # mw reverse recompute: per layer, the carry candidates
    dms_chunked_candidates: list[Any] | None = None


@dataclass
class AtomBaseModelOutputWithPastAndCR(AtomChunkedOutputs, BaseModelOutputWithPast):
    """Eviction base model output with compression ratio.

    Args:
        cr: (`float`, *optional*, returned when eviction cache is used):
            Compression ratio, that is size of cache without compression
            divided by size of cache with compression
        dms_frac_closed: (`torch.Tensor`, *optional*, returned when eviction cache is used):
            Per head average number of tokens (soft) evicted, used for compression loss computation.
    """

    cr: float | None = None
    dms_frac_closed: torch.Tensor | None = None
    dms_memory_reads_loss: torch.Tensor | None = None
    dms_simulated_memory_reads: torch.Tensor | None = None
    dms_simulated_attention_interactions: torch.Tensor | None = None


@dataclass
class AtomCausalLMOutputWithPastAndCR(AtomChunkedOutputs, CausalLMOutputWithPast):
    """Eviction causal LM output with compression ratio.

    Args:
        cr: (`float`, *optional*, returned when eviction cache is used):
            Compression ratio, that is size of cache without compression
            divided by size of cache with compression
        dms_frac_closed: (`torch.Tensor`, *optional*, returned when eviction cache is used):
            Per head average number of tokens (soft) evicted, used for compression loss computation.
    """

    cr: float | None = None
    dms_loss: torch.Tensor | None = None
    dms_frac_closed: torch.Tensor | None = None
    dms_memory_reads_loss: torch.Tensor | None = None
    dms_simulated_memory_reads: torch.Tensor | None = None
    dms_simulated_attention_interactions: torch.Tensor | None = None
    # sequence-chunked distillation (dms_skip_logits / dms_distill_chunked
    # forward kwargs): logits stay None and these carry the results instead
    last_hidden_state: torch.Tensor | None = None
    dms_distil_loss: torch.Tensor | None = None
    dms_detached_lm_loss: torch.Tensor | None = None
    dms_detached_span_lm_loss: torch.Tensor | None = None


# =============================================================================
# Sequence-chunked distillation loss (training)
# =============================================================================


def _chunk_distill_and_lm_terms(
    student_hidden_chunk: torch.Tensor,
    teacher_hidden_chunk: torch.Tensor,
    compute_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    distill_mask_chunk: torch.Tensor,
    target_ids_chunk: torch.Tensor,
    lm_neg_mask_chunk: torch.Tensor,
    span_neg_mask_chunk: torch.Tensor,
    vocab_chunk: int,
):
    """KL sum and LM-metric logp sum for one sequence chunk.

    Mirrors engine.distillation_loss (fp32 lse + vocab-chunked logp) and
    engine.calc_lm_loss (logits-dtype lse, next-token gather) on a slice of
    positions; the caller accumulates sums and divides by the global mask
    counts, so the result is exact up to fp reassociation across chunks.
    """
    student_logits = compute_logits_fn(student_hidden_chunk)
    with torch.no_grad():
        teacher_logits = compute_logits_fn(teacher_hidden_chunk)

    s_lse = torch.logsumexp(student_logits.float(), dim=-1)
    t_lse = torch.logsumexp(teacher_logits.float(), dim=-1)
    token_kl = torch.zeros_like(s_lse, dtype=torch.float32)
    vocab_size = student_logits.shape[-1]
    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        s_logp = student_logits[..., start:end].float() - s_lse[:, :, None]
        t_logp = teacher_logits[..., start:end].float() - t_lse[:, :, None]
        token_kl = token_kl + (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)
    kl_sum = token_kl.masked_fill(~distill_mask_chunk, 0.0).sum()

    with torch.no_grad():
        lm_logits = student_logits[:, : target_ids_chunk.shape[1]]
        lm_lse = torch.logsumexp(lm_logits, dim=-1)
        source_raw = lm_logits.gather(dim=-1, index=target_ids_chunk[:, :, None])[:, :, 0]
        source_logp = source_raw - lm_lse
        lm_logp_sum = source_logp.masked_fill(lm_neg_mask_chunk, 0.0).sum()
        span_logp_sum = source_logp.masked_fill(span_neg_mask_chunk, 0.0).sum()

    return kl_sum, lm_logp_sum, span_logp_sum


def chunked_distillation_and_lm_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    compute_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    distill_loss_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_mask: torch.Tensor,
    seq_chunk: int,
    vocab_chunk: int,
    span_lm_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Sequence-chunked equivalent of engine.distillation_loss + calc_lm_loss.

    Computes the forward-KL distillation loss and the detached LM-loss metric
    directly from hidden states, so full-sequence full-vocab logits are never
    materialized (65536 tokens x a 262144-token vocabulary in bf16 = 32 GiB per model,
    and the loss's full-tensor .float() would need 64 GiB more). Each chunk's logits + KL run under non-reentrant
    activation checkpointing, so the backward also re-materializes one chunk
    at a time.

    Must be called INSIDE the model's forward: compute_logits_fn closes over
    lm_head, whose FSDP flat param is only gathered within the root module's
    forward/backward. Teacher logits are computed with the same
    compute_logits_fn: student and teacher are one model and share the
    frozen lm_head.

    span_lm_mask marks assistant-produced TOKENS (masked distillation);
    when given, a third value is returned: the LM metric restricted to targets
    inside that mask (the assistant-span det_lm variant). It is a metric only
    and never affects distil_loss, whose mask arrives pre-composed in
    distill_loss_mask.

    Returns (distil_loss, detached_lm_loss, detached_span_lm_loss | None).
    """
    assert student_hidden.shape == teacher_hidden.shape, (
        f"{student_hidden.shape} != {teacher_hidden.shape}"
    )
    assert not teacher_hidden.requires_grad, "teacher_hidden must be detached"
    seq_len = student_hidden.shape[1]

    target_ids = input_ids[:, 1:]
    lm_neg_mask = torch.logical_or(~attention_mask[:, :-1], ~attention_mask[:, 1:])
    lm_neg_mask = torch.logical_or(lm_neg_mask, ~eos_mask[:, :-1])
    if span_lm_mask is not None:
        span_neg_mask = torch.logical_or(lm_neg_mask, ~span_lm_mask[:, 1:])
    else:
        span_neg_mask = lm_neg_mask

    kl_sum = None
    lm_logp_sum = None
    span_logp_sum = None
    for start in range(0, seq_len, seq_chunk):
        end = min(start + seq_chunk, seq_len)
        # the final sequence position has no next-token target (calc_lm_loss
        # drops it via [:, :-1]); the KL still covers it
        lm_end = min(end, seq_len - 1)
        chunk_kl, chunk_lm, chunk_span = torch.utils.checkpoint.checkpoint(
            _chunk_distill_and_lm_terms,
            student_hidden[:, start:end],
            teacher_hidden[:, start:end],
            compute_logits_fn,
            distill_loss_mask[:, start:end],
            target_ids[:, start:lm_end],
            lm_neg_mask[:, start:lm_end],
            span_neg_mask[:, start:lm_end],
            vocab_chunk,
            use_reentrant=False,
        )
        kl_sum = chunk_kl if kl_sum is None else kl_sum + chunk_kl
        lm_logp_sum = chunk_lm if lm_logp_sum is None else lm_logp_sum + chunk_lm
        span_logp_sum = chunk_span if span_logp_sum is None else span_logp_sum + chunk_span

    distil_loss = kl_sum / distill_loss_mask.sum().clamp_min(1)
    detached_lm_loss = (-lm_logp_sum / (~lm_neg_mask).sum().clamp_min(1)).detach()
    if span_lm_mask is None:
        return distil_loss, detached_lm_loss, None
    detached_span_lm_loss = (
        -span_logp_sum / (~span_neg_mask).sum().clamp_min(1)
    ).detach()
    return distil_loss, detached_lm_loss, detached_span_lm_loss


# =============================================================================
# Attention input preparation and output processing
# =============================================================================


def _compile_unless_disabled(fn: Callable) -> Callable:
    """torch.compile, unless ATOM_DISABLE_CORE_COMPILE=1 selects eager.

    These two functions run the layer's projections, so dynamo fake-tensorizes
    their weights. Under FSDP1 per-layer wrapping with mixed precision and
    use_orig_params, the second grad-accum microbatch re-traces with bf16
    param views carrying fp32 grad views (the flat param's grad is re-viewed
    onto every orig param, frozen ones included), which fake-tensorization
    rejects: "attempting to assign a gradient with dtype 'float' to a tensor
    with dtype 'c10::BFloat16'". Eager costs throughput only; flex_attention
    keeps its own compile (it traces activations, not params).
    """
    if os.environ.get("ATOM_DISABLE_CORE_COMPILE") == "1":
        return fn
    return torch.compile()(fn)


_PROJECTIONS_PER_SHAPE = False
# torch.compile as imported: the projections compile on their first call in either mode, and a
# caller that replaces torch.compile later (a test that runs some code eager) keeps them compiled,
# as when they were compiled at import
_COMPILE = torch.compile


def compile_projections_per_shape() -> None:
    """From here on this process runs the layer's projections
    (prepare_attention_input, post_process_attention_output) through a graph
    compiled for each set of input shapes, never through one generalised over
    shapes. Compiled by default, the first call runs a graph specialised to its
    shapes and, once a shape changes, a graph generalised over shapes serves
    every later call, the first shapes' included; the two round differently in
    rare elements. A pass that must reproduce another bit for bit (the exact
    carry gradient's reverse pass and its sweep) runs the graph its shapes ran
    before when every shape keeps its own graph."""
    global _PROJECTIONS_PER_SHAPE
    _PROJECTIONS_PER_SHAPE = True


def fail_past_the_recompile_limit(compile_limit: int = 72) -> None:
    """From here on this process keeps at least ``compile_limit`` graphs of each
    compiled function (setup_compile_limit_for_dms), and a call that would
    compile past them fails instead of running the function eagerly. Past the
    limit dynamo runs eagerly every call whose guards (the grad mode, an
    input's requires_grad, a shape) match none of the graphs kept, while the
    calls that match one keep running it: two passes whose guards differ (the
    exact carry gradient's sweep and its reverse pass) would run a function one
    compiled and the other eagerly, which round apart."""
    setup_compile_limit_for_dms(compile_limit)
    torch._dynamo.config.fail_on_recompile_limit_hit = True


def _projection(fn: Callable) -> Callable:
    """_compile_unless_disabled for the layer's projections; after
    compile_projections_per_shape, compiled without dynamic shapes (a graph per
    set of shapes: a chunk's length is one of a few, so a few graphs)."""
    if os.environ.get("ATOM_DISABLE_CORE_COMPILE") == "1":
        return fn
    compiled = {}

    @functools.wraps(fn)
    def projection(*args, **kwargs):
        per_shape = _PROJECTIONS_PER_SHAPE
        if per_shape not in compiled:
            # the function passed in: torch.compile's decorator form looks torch.compile up again
            compiled[per_shape] = _COMPILE(fn, dynamic=False) if per_shape else _COMPILE(fn)
        return compiled[per_shape](*args, **kwargs)

    projection._torchdynamo_orig_callable = fn
    return projection


@_projection
def prepare_attention_input(
    pre_attn_norm_hidden_states: torch.Tensor,
    post_attn_norm_hidden_states: torch.Tensor,
    q_proj_fn: torch.nn.Linear,
    k_proj_fn: torch.nn.Linear,
    v_proj_fn: torch.nn.Linear | None,
    q_norm_fn: torch.nn.Module,
    k_norm_fn: torch.nn.Module,
    head_dim: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dms_proj_alpha_norm_fn: torch.nn.Module,
    dms_proj_alpha_fn: torch.nn.Linear,
    dms_decision_scale: float,
    dms_initial_decision_offset: float,
    dms_training: bool,
    dms_disable_eviction: bool,
    dms_tau: float,
    apply_rotary_pos_emb_fn: Callable,
    dms_teacher_mode: bool,
    dms_noise: torch.Tensor | None = None,
    v_norm_fn: torch.nn.Module | None = None,
):
    """Prepare query, key, value, and eviction decision tensors for attention.

    `v_proj_fn=None` means the model shares its K/V projection: values reuse
    the raw key projection so the GEMM runs once. `v_norm_fn` normalizes value
    states over head_dim (for models that apply an RMSNorm to values); None
    keeps values as projected.
    """
    batch, seq_len, _hidden_dim = pre_attn_norm_hidden_states.size()

    query_states = q_norm_fn(
        q_proj_fn(post_attn_norm_hidden_states)
        .view(batch, seq_len, -1, head_dim)
        .transpose(1, 2)
    )

    key_projected = (
        k_proj_fn(post_attn_norm_hidden_states)
        .view(batch, seq_len, -1, head_dim)
        .transpose(1, 2)
    )
    key_states = k_norm_fn(key_projected)
    pre_rope_key_states = key_states
    if v_proj_fn is None:
        # shared K/V projection: values reuse the
        # raw key projection instead of running the same GEMM twice
        value_states = key_projected
    else:
        value_states = (
            v_proj_fn(post_attn_norm_hidden_states)
            .view(batch, seq_len, -1, head_dim)
            .transpose(1, 2)
        )
    if v_norm_fn is not None:
        value_states = v_norm_fn(value_states)

    _, num_q_heads, _, _ = query_states.size()
    _, num_kv_heads, _, _ = key_states.size()
    gqa_factor = num_q_heads // num_kv_heads

    decision_logits = (
        dms_proj_alpha_fn(dms_proj_alpha_norm_fn(pre_attn_norm_hidden_states))
        * dms_decision_scale
        - dms_initial_decision_offset
    )
    assert decision_logits.shape == (batch, seq_len, num_kv_heads), (
        f"decision_logits.shape: {decision_logits.shape} != {(batch, seq_len, num_kv_heads)}"
    )
    decision_logits = decision_logits.transpose(1, 2)

    query_states, key_states = apply_rotary_pos_emb_fn(
        query_states, key_states, cos, sin
    )

    if dms_training and not dms_teacher_mode:
        assert dms_noise is not None, (
            "dms_noise is None when dms_training and not dms_teacher_mode"
        )
        dms_noise = dms_noise.to(decision_logits.device)
        _probs, decisions, decision_logits = get_gating_with_noise(
            gating_weights=decision_logits, noise=dms_noise, tau=dms_tau
        )
    else:
        decisions = (decision_logits > 0).to(decision_logits.dtype)
    assert decisions.shape == (batch, num_kv_heads, seq_len), (
        f"decisions.shape: {decisions.shape} != {(batch, num_kv_heads, seq_len)}"
    )

    flash_attn_query_states = query_states.reshape(
        batch * num_kv_heads, gqa_factor, seq_len, head_dim
    ).transpose(1, 2)

    if dms_disable_eviction or dms_teacher_mode:
        decisions = torch.zeros_like(decisions)
        decision_logits = torch.full_like(decision_logits, fill_value=-1000.0)

    return (
        flash_attn_query_states,
        key_states,
        pre_rope_key_states,
        value_states,
        decisions,
        decision_logits,
    )


@_projection
def post_process_attention_output(
    attn_output: torch.Tensor,
    o_proj: torch.nn.Linear,
):
    """Reshape attention output and apply output projection."""
    batch, heads_kv, seq_len_q, gqa_factor, head_dim = attn_output.size()

    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(
        batch, seq_len_q, heads_kv * gqa_factor * head_dim
    ).contiguous()

    attn_output = o_proj(attn_output)

    return attn_output


def get_gating_with_noise(
    gating_weights: torch.Tensor, noise: torch.Tensor, tau: float
):
    """Apply Gumbel noise to gating weights and return discretized decisions."""
    assert gating_weights.shape == noise.shape, (
        f"gating_weights.shape: {gating_weights.shape} != noise.shape {noise.shape}"
    )

    tau = float(tau)
    assert math.isfinite(tau) and tau > 0, f"tau: {tau} is not finite and positive"

    logits = (gating_weights.float() + noise.float()) / tau
    probs = torch.nn.functional.sigmoid(logits)

    discretized = (probs > 0.5).to(probs.dtype) - probs.detach() + probs

    return probs, discretized, logits


def compute_dms_memory_reads_loss(
    decisions: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Return active causal interaction fraction from STE eviction decisions."""
    assert decisions.ndim == 3, (
        f"decisions.ndim: {decisions.ndim} != 3 (batch, heads, seq_len)"
    )
    assert window_size > 0, f"window_size: {window_size} is not positive"

    seq_len = decisions.size(-1)
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"

    _post_window_reads, total_interactions = compute_dms_simulated_memory_reads(
        decisions=decisions,
        window_size=window_size,
    )
    dense_interactions = _compute_dense_causal_interactions(
        seq_len=seq_len,
        device=decisions.device,
    )
    return total_interactions / dense_interactions


def _compute_dense_causal_interactions(
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return dense causal score/value interactions for a sequence."""
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    value = seq_len * (seq_len + 1) / 2.0
    return torch.tensor(value, dtype=torch.float32, device=device)


def _compute_local_attention_interactions(
    seq_len: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return causal interactions inside the always-open local window."""
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    assert window_size > 0, f"window_size: {window_size} is not positive"
    if seq_len <= window_size:
        value = seq_len * (seq_len + 1) / 2.0
    else:
        value = window_size * (window_size + 1) / 2.0
        value += (seq_len - window_size) * window_size
    return torch.tensor(value, dtype=torch.float32, device=device)


def compute_dms_simulated_memory_reads(
    decisions: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count inference reads from one-shot eviction discrete decisions.

    Returns per-batch tensors:
    - post-window reads outside the local window
    - total active attention interactions including the local window
    """
    assert decisions.ndim == 3, (
        f"decisions.ndim: {decisions.ndim} != 3 (batch, heads, seq_len)"
    )
    assert window_size > 0, f"window_size: {window_size} is not positive"

    batch, _heads, seq_len = decisions.size()
    retain_values = 1.0 - decisions.float()
    positions = torch.arange(seq_len, device=decisions.device, dtype=torch.float32)
    post_window_read_counts = torch.clamp(
        seq_len - positions - window_size,
        min=0.0,
    )
    post_window_reads = (
        retain_values * post_window_read_counts
    ).sum(dim=-1).mean(dim=1)
    local_interactions = _compute_local_attention_interactions(
        seq_len=seq_len,
        window_size=window_size,
        device=decisions.device,
    )
    total_interactions = post_window_reads + local_interactions
    assert post_window_reads.size() == (batch,), (
        f"post_window_reads.size(): {post_window_reads.size()} != batch: {batch}"
    )
    return post_window_reads, total_interactions


# =============================================================================
# Decoder layer loop
# =============================================================================


def run_decoder_layers(
    decoder_layers: list[torch.nn.Module],
    hidden_states: torch.Tensor,
    **kwargs: Any,
):
    """Pass hidden states through decoder layers.

    Returns the final hidden states along with
    the per head average number of tokens (soft) evicted.
    """
    acc_dms_frac_closed = 0
    acc_dms_memory_reads_loss = 0
    acc_dms_simulated_memory_reads = 0
    acc_dms_simulated_attention_interactions = 0
    num_layers = 0
    num_memory_reads_layers = 0
    num_simulated_memory_read_layers = 0
    for dl in decoder_layers:
        layer_output = dl(
            hidden_states,
            **kwargs,
        )
        if len(layer_output) == 2:
            hidden_states, dms_frac_closed = layer_output
            dms_memory_reads_loss = None
            dms_simulated_memory_reads = None
            dms_simulated_attention_interactions = None
        elif len(layer_output) == 3:
            hidden_states, dms_frac_closed, dms_memory_reads_loss = layer_output
            dms_simulated_memory_reads = None
            dms_simulated_attention_interactions = None
        elif len(layer_output) == 5:
            (
                hidden_states,
                dms_frac_closed,
                dms_memory_reads_loss,
                dms_simulated_memory_reads,
                dms_simulated_attention_interactions,
            ) = layer_output
        else:
            raise ValueError(
                f"Invalid decoder layer output length: {len(layer_output)}"
            )
        if dms_frac_closed is not None:
            num_layers += 1
            acc_dms_frac_closed += dms_frac_closed
        if dms_memory_reads_loss is not None:
            num_memory_reads_layers += 1
            acc_dms_memory_reads_loss += dms_memory_reads_loss
        if dms_simulated_memory_reads is not None:
            assert dms_simulated_attention_interactions is not None, (
                "dms_simulated_attention_interactions is None when "
                "dms_simulated_memory_reads is not None"
            )
            num_simulated_memory_read_layers += 1
            acc_dms_simulated_memory_reads += dms_simulated_memory_reads
            acc_dms_simulated_attention_interactions += (
                dms_simulated_attention_interactions
            )

    # NOTE: assumption that each attention enabled layer has the same number of attention heads
    dms_frac_closed = acc_dms_frac_closed / num_layers if num_layers > 0 else None
    dms_memory_reads_loss = (
        acc_dms_memory_reads_loss / num_memory_reads_layers
        if num_memory_reads_layers > 0
        else None
    )
    dms_simulated_memory_reads = (
        acc_dms_simulated_memory_reads / num_simulated_memory_read_layers
        if num_simulated_memory_read_layers > 0
        else None
    )
    dms_simulated_attention_interactions = (
        acc_dms_simulated_attention_interactions / num_simulated_memory_read_layers
        if num_simulated_memory_read_layers > 0
        else None
    )
    return (
        hidden_states,
        dms_frac_closed,
        dms_memory_reads_loss,
        dms_simulated_memory_reads,
        dms_simulated_attention_interactions,
    )


def dms_run_decoder_layers(
    decoder_layers: list[torch.nn.Module],
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Any,
    **kwargs: Any,
):
    """Put the cache in decode mode (one new token over a filled cache) or
    prefill mode, then run the decoder layers (run_decoder_layers)."""
    # a BlockMask: a packed training tree (dense, one pass)
    assert attention_mask is None or isinstance(attention_mask, BlockMask) or attention_mask.ndim == 4, (
        f"attention_mask.ndim: {attention_mask.ndim}"
    )
    if (
        hidden_states.size(1) == 1
        and past_key_values is not None
        and len(past_key_values) > 0
        and past_key_values[0].get_seq_length() > 0
    ):
        if past_key_values.current_mode != Mode.INFERENCE:
            past_key_values.inference_mode()
    elif past_key_values is not None:
        past_key_values.prefill_mode()
    return run_decoder_layers(
        decoder_layers=decoder_layers,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        **kwargs,
    )
