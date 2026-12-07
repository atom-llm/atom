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

"""Eviction attention: dispatch, training mode (FlexAttention), and inference mode (Flash Attention)."""

import functools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from atom.cache import AtomCache
from atom.cache_multi_window import gate_only_log_retention
from atom.engine.state import (
    NEVER_EVICTED,
    advance_multi_window_carried_state,
    compute_multi_window_inference_state,
)
from atom.logging import get_logger

if TYPE_CHECKING:
    from atom.cache import AtomCombinedCacheLayer

logger = get_logger("Attention")

try:
    from flash_attn import flash_attn_with_kvcache
except ImportError as e:
    logger.warning(f"Error importing flash_attn_with_kvcache: {e}")
    flash_attn_with_kvcache = None

try:
    from atom.attention_prefill import (
        compiled_flex_attention,
        dms_run_prefill_flex,
        gather_paged_prefix,
    )
except ImportError as e:
    logger.warning(f"Error importing dms_run_prefill_flex: {e}")
    dms_run_prefill_flex = None
    compiled_flex_attention = None
    gather_paged_prefix = None


# =============================================================================
# Dispatch
# =============================================================================


def dms_attention(
    new_q_flash: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    decisions: torch.Tensor,
    decision_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_idx: int,
    dms_cache: AtomCache | None,
    attn_scaling: float,
    window_size: int,
    train_attn_kwargs: dict[str, Any] = {},
    multi_window_params: dict[str, Any] | None = None,
    multi_window_read_metrics_enabled: bool = True,
    multi_window_read_metrics_grad_enabled: bool = False,
    eval_flex_kernel_options: dict[str, Any] | None = None,
    prefill_attend_out: dict | None = None,
):
    """Handles prefill/inference of the eviction caches.

    If dms_cache is None, we are in train mode, otherwise we are in eval mode.
    `eval_flex_kernel_options` reaches the eval-path FlexAttention prefills
    (train mode carries its options inside train_attn_kwargs); needed where
    the default tile configs overflow shared memory (head_dim 512 on an
    H100 needs fwd_num_stages 2, like the training path).
    `prefill_attend_out`, when given, receives under "attend" the first
    prefill's attention as a function of the flash-layout queries (same keys,
    mask, kernel and output layout): KV-shared layers (layers that reuse an
    earlier layer's keys and values) attend over their source layer's prompt without writing a cache.
    """
    if dms_cache is None:
        # train mode
        attn_output = dms_attn_train_mode(
            q_flash=new_q_flash,
            k=new_k,
            v=new_v,
            decision_logits=decision_logits,
            attention_mask=attention_mask,
            layer_idx=layer_idx,
            attn_scaling=attn_scaling,
            window_size=window_size,
            train_attn_kwargs=train_attn_kwargs,
            multi_window_params=multi_window_params,
            multi_window_read_metrics_enabled=multi_window_read_metrics_enabled,
            multi_window_read_metrics_grad_enabled=multi_window_read_metrics_grad_enabled,
        )
        multi_window_closed_values = attn_output[1]
        multi_window_memory_reads_loss = attn_output[2]
        multi_window_simulated_memory_reads = attn_output[3]
        multi_window_simulated_attention_interactions = attn_output[4]
        attn_output = attn_output[0]
    elif multi_window_params is not None:
        # eval mode, multi-window eviction
        attn_output = dms_attn_eval_mode_multi_window(
            new_q_flash=new_q_flash,
            new_k=new_k,
            new_v=new_v,
            attention_mask=attention_mask,
            layer_idx=layer_idx,
            dms_cache=dms_cache,
            attn_scaling=attn_scaling,
            window_size=window_size,
            multi_window_params=multi_window_params,
            flex_kernel_options=eval_flex_kernel_options,
            prefill_attend_out=prefill_attend_out,
        )
        multi_window_closed_values = None
        multi_window_memory_reads_loss = None
        multi_window_simulated_memory_reads = None
        multi_window_simulated_attention_interactions = None
    else:
        # eval mode
        decisions = decisions.to(torch.int32)

        prefill_attn_fn_kwargs = {}
        if eval_flex_kernel_options is not None and compiled_flex_attention is not None:
            prefill_attn_fn_kwargs["flex_attention_fn"] = functools.partial(
                compiled_flex_attention, kernel_options=eval_flex_kernel_options
            )
        attn_output = dms_attn_eval_mode(
            new_q_flash=new_q_flash,
            new_k=new_k,
            new_v=new_v,
            decisions=decisions,
            attention_mask=attention_mask,
            layer_idx=layer_idx,
            dms_cache=dms_cache,
            attn_scaling=attn_scaling,
            prefill_attn_fn_kwargs=prefill_attn_fn_kwargs,
            prefill_attend_out=prefill_attend_out,
        )
        multi_window_closed_values = None
        multi_window_memory_reads_loss = None
        multi_window_simulated_memory_reads = None
        multi_window_simulated_attention_interactions = None

    return (
        attn_output,
        multi_window_closed_values,
        multi_window_memory_reads_loss,
        multi_window_simulated_memory_reads,
        multi_window_simulated_attention_interactions,
    )


# =============================================================================
# Training mode (FlexAttention with soft gating)
# =============================================================================

MASK_VALUE = -50000.0  # score used to mask tokens in attention


def get_multi_window_retention_valid_mask(
    seq_len: int,
    num_windows: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return [seq_len, num_windows] mask for valid key/crossing pairs."""
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    assert num_windows > 0, f"num_windows: {num_windows} is not positive"
    assert window_size > 0, f"window_size: {window_size} is not positive"
    key_idx = torch.arange(seq_len, device=device)
    offsets = torch.arange(1, num_windows + 1, device=device) * window_size
    return key_idx[:, None] + offsets[None, :] < seq_len


def compute_multi_window_cumulative_log_retention_from_scores(
    token_window_scores: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Return cumulative log-retention from raw [token, window] keep logits."""
    page_batch, seq_len, num_windows = token_window_scores.size()
    assert page_batch > 0, f"page_batch: {page_batch} is not positive"
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    assert num_windows > 0, f"num_windows: {num_windows} is not positive"
    assert window_size > 0, f"window_size: {window_size} is not positive"
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )

    valid_crossing = get_multi_window_retention_valid_mask(
        seq_len=seq_len,
        num_windows=num_windows,
        window_size=window_size,
        device=token_window_scores.device,
    )
    crossing_log_retention = torch.nn.functional.logsigmoid(
        token_window_scores.float()
    )
    crossing_log_retention = torch.where(
        valid_crossing[None, :, :],
        crossing_log_retention,
        torch.zeros_like(crossing_log_retention),
    )
    cumulative_log_retention = crossing_log_retention.cumsum(dim=-1)
    cumulative_log_retention = torch.where(
        valid_crossing[None, :, :],
        cumulative_log_retention,
        torch.zeros_like(cumulative_log_retention),
    )
    assert cumulative_log_retention.size() == (page_batch, seq_len, num_windows), (
        f"cumulative_log_retention.size(): {cumulative_log_retention.size()} "
        f"!= {(page_batch, seq_len, num_windows)}"
    )
    return cumulative_log_retention


def _straight_through_cumulative_survival(
    cumulative_log_retention: torch.Tensor,
) -> torch.Tensor:
    """Discretize cumulative survival while keeping gradients through exp(R)."""
    cumulative_survival = torch.exp(cumulative_log_retention.float())
    hard_survival = (cumulative_survival >= 0.5).to(cumulative_survival.dtype)
    return hard_survival - cumulative_survival.detach() + cumulative_survival


def compute_multi_window_memory_reads_loss(
    cumulative_log_retention: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Return active causal interaction fraction from cumulative log-retention."""
    page_batch, seq_len, num_windows = cumulative_log_retention.size()
    assert window_size > 0, f"window_size: {window_size} is not positive"
    assert num_windows > 0, f"num_windows: {num_windows} is not positive"
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )
    assert seq_len > window_size, (
        f"seq_len: {seq_len} is not larger than window_size: {window_size}"
    )

    _post_window_reads, total_interactions = compute_multi_window_simulated_memory_reads(
        cumulative_log_retention=cumulative_log_retention,
        window_size=window_size,
    )
    dense_interactions = _compute_dense_causal_interactions(
        seq_len=seq_len,
        device=cumulative_log_retention.device,
    )
    loss = total_interactions / dense_interactions
    assert loss.size() == (page_batch,), (
        f"loss.size(): {loss.size()} != page_batch: {page_batch}"
    )
    return loss


def _compute_dense_causal_interactions(
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    value = seq_len * (seq_len + 1) / 2.0
    return torch.tensor(value, dtype=torch.float32, device=device)


def _compute_local_attention_interactions(
    seq_len: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    assert seq_len > 0, f"seq_len: {seq_len} is not positive"
    assert window_size > 0, f"window_size: {window_size} is not positive"
    if seq_len <= window_size:
        value = seq_len * (seq_len + 1) / 2.0
    else:
        value = window_size * (window_size + 1) / 2.0
        value += (seq_len - window_size) * window_size
    return torch.tensor(value, dtype=torch.float32, device=device)


def compute_multi_window_simulated_memory_reads(
    cumulative_log_retention: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count inference reads from multi-window discrete retention decisions.

    Returns per page-batch tensors:
    - post-window reads outside the local window
    - total active attention interactions including the local window
    """
    page_batch, seq_len, num_windows = cumulative_log_retention.size()
    assert window_size > 0, f"window_size: {window_size} is not positive"
    assert num_windows > 0, f"num_windows: {num_windows} is not positive"

    key_idx = torch.arange(
        seq_len,
        device=cumulative_log_retention.device,
        dtype=torch.float32,
    )
    range_idx = torch.arange(
        num_windows,
        device=cumulative_log_retention.device,
        dtype=torch.float32,
    )
    valid_crossing = get_multi_window_retention_valid_mask(
        seq_len=seq_len,
        num_windows=num_windows,
        window_size=window_size,
        device=cumulative_log_retention.device,
    )
    cumulative_log_retention = torch.where(
        valid_crossing[None, :, :],
        cumulative_log_retention.float(),
        torch.zeros_like(cumulative_log_retention, dtype=torch.float32),
    )
    survive = _straight_through_cumulative_survival(cumulative_log_retention)

    sequence_remaining = (seq_len - key_idx)[None, :]
    range_min_distance = (range_idx + 1.0) * window_size
    range_read_counts = torch.clamp(
        sequence_remaining[:, :, None] - range_min_distance,
        min=0.0,
        max=float(window_size),
    )
    post_window_reads = (
        torch.where(
            valid_crossing[None, :, :],
            survive,
            torch.zeros_like(survive),
        )
        * range_read_counts
    ).sum(dim=(1, 2))

    local_interactions = _compute_local_attention_interactions(
        seq_len=seq_len,
        window_size=window_size,
        device=cumulative_log_retention.device,
    )
    total_interactions = post_window_reads + local_interactions
    return post_window_reads, total_interactions


def compute_multi_window_scorer_features(
    multi_window_params: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The qk scorer's (key_features, decision_features), each [batch, kv_heads, seq_len, r].

    The keep logit for token k decided at position j = k + c * window_size is
    dot(key_features[:, :, k], decision_features[:, :, j]): key_features are post-RoPE
    keys; decision_features are F q with a full [head_dim, head_dim] matrix F per KV
    head and q the GQA-mean post-RoPE query. Tokens in memory need no extra scorer state.
    """
    key_features = multi_window_params["qk_key_states"]
    query_states = multi_window_params["query_states"]
    qk_scorer = multi_window_params["qk_scorer"]
    assert query_states.size() == key_features.size(), (
        f"query_states.size(): {query_states.size()} != key size: {key_features.size()}"
    )
    head_dim = key_features.size(-1)
    assert qk_scorer.size() == (key_features.size(1), head_dim, head_dim), (
        f"qk_scorer.size(): {qk_scorer.size()} != "
        f"{(key_features.size(1), head_dim, head_dim)}"
    )
    decision_features = torch.einsum("bhsd,hde->bhse", query_states, qk_scorer)
    return key_features, decision_features


def gate_only_cumulative_log_retention(
    keep_logit: torch.Tensor,  # [batch, kv_heads, seq_len]
    window_size: int,
    noise: torch.Tensor | None = None,  # [batch, kv_heads, seq_len, num_windows], crossing 0 read
    tau: float = 1.0,
) -> torch.Tensor | None:
    """compute_multi_window_cumulative_log_retention_from_features under
    dms_multi_window_gate_only: the same layout, invalid tail entries 0, with
    every valid crossing of a key holding its one decision."""
    batch, kv_heads, seq_len = keep_logit.size()
    if seq_len <= window_size:
        return None
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )
    num_windows = seq_len // window_size - 1
    retention = gate_only_log_retention(
        keep_logit, tau, None if noise is None else noise[..., 0]
    ).reshape(batch * kv_heads, seq_len, 1)
    crossing = torch.arange(1, num_windows + 1, device=keep_logit.device)[None, :]
    valid = torch.arange(seq_len, device=keep_logit.device)[:, None] + crossing * window_size < seq_len
    return retention * valid


def compute_multi_window_token_window_scores_from_features(
    key_features: torch.Tensor,
    decision_features: torch.Tensor,
    window_size: int,
    initial_alpha_bias: float,
    score_scale: float = 1.0,
) -> torch.Tensor | None:
    """Compute raw keep logits from scorer features.

    key_features, decision_features: [batch, kv_heads, seq_len, r]
    returns: [batch * kv_heads, seq_len, num_windows]

    For flattened batch/head index p, key position k, and crossing c:
    output[p, k, c] is produced at k + c * window_size and first applies at
    k + (c + 1) * window_size. Invalid tail crossings are padded with 0.0 and
    masked by downstream consumers.
    """
    batch, kv_heads, seq_len, _r = key_features.size()
    assert decision_features.size() == key_features.size(), (
        f"decision_features.size(): {decision_features.size()} != key size: {key_features.size()}"
    )
    assert window_size > 0, f"window_size: {window_size} is not positive"
    if seq_len <= window_size:
        return None
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )

    num_total_windows = seq_len // window_size
    num_windows = num_total_windows - 1
    if num_windows == 0:
        return None
    initial_alpha_bias = float(initial_alpha_bias)
    assert initial_alpha_bias >= 0, (
        f"initial_alpha_bias: {initial_alpha_bias} is negative"
    )
    score_scale = float(score_scale)
    assert score_scale > 0, f"score_scale: {score_scale} is not positive"

    page_batch = batch * kv_heads
    key_low_rank = key_features.reshape(page_batch, seq_len, -1)
    boundary_low_rank = decision_features.reshape(page_batch, seq_len, -1)

    token_window_scores = []
    for crossing_idx in range(num_windows):
        decision_offset = crossing_idx * window_size
        application_offset = (crossing_idx + 1) * window_size
        valid_len = seq_len - application_offset
        assert valid_len > 0, f"valid_len: {valid_len} is not positive"
        pair_logits = (
            key_low_rank[:, :valid_len, :].float()
            * boundary_low_rank[
                :, decision_offset : decision_offset + valid_len, :
            ].float()
        ).sum(dim=-1)
        pair_logits = pair_logits * score_scale + initial_alpha_bias
        token_window_scores.append(
            torch.nn.functional.pad(
                pair_logits,
                (0, application_offset),
                value=0.0,
            )
        )

    return torch.stack(token_window_scores, dim=-1)


def compute_multi_window_cumulative_log_retention_from_features(
    key_features: torch.Tensor,
    decision_features: torch.Tensor,
    window_size: int,
    initial_alpha_bias: float,
    score_scale: float = 1.0,
    noise: torch.Tensor | None = None,
    tau: float = 1.0,
    key_bias: torch.Tensor | None = None,  # [batch, kv_heads, seq_len] keep logits per key
) -> torch.Tensor | None:
    """Compute cumulative log-retention from scorer features without storing keep logits.

    `key_bias` is added to every crossing's keep logit of a key; it defaults to the
    uniform bias only."""
    batch, kv_heads, seq_len, _r = key_features.size()
    assert decision_features.size() == key_features.size(), (
        f"decision_features.size(): {decision_features.size()} != key size: {key_features.size()}"
    )
    assert window_size > 0, f"window_size: {window_size} is not positive"
    tau = float(tau)
    assert math.isfinite(tau) and tau > 0, f"tau: {tau} is not finite and positive"
    if noise is not None:
        assert noise.size()[:3] == (batch, kv_heads, seq_len), (
            f"noise.size()[:3]: {noise.size()[:3]} != {(batch, kv_heads, seq_len)}"
        )
    if seq_len <= window_size:
        return None
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )

    num_total_windows = seq_len // window_size
    num_windows = num_total_windows - 1
    if num_windows == 0:
        return None
    if noise is not None:
        assert noise.size() == (batch, kv_heads, seq_len, num_windows), (
            f"noise.size(): {noise.size()} != {(batch, kv_heads, seq_len, num_windows)}"
        )
    initial_alpha_bias = float(initial_alpha_bias)
    assert initial_alpha_bias >= 0, (
        f"initial_alpha_bias: {initial_alpha_bias} is negative"
    )
    score_scale = float(score_scale)
    assert score_scale > 0, f"score_scale: {score_scale} is not positive"

    page_batch = batch * kv_heads
    key_low_rank = key_features.reshape(page_batch, seq_len, -1)
    boundary_low_rank = decision_features.reshape(page_batch, seq_len, -1)
    if noise is not None:
        noise = noise.reshape(page_batch, seq_len, num_windows)
    if key_bias is not None:
        key_bias = key_bias.reshape(page_batch, seq_len).float()
    cumulative_log_retention = key_low_rank.new_zeros(
        (page_batch, seq_len, num_windows),
        dtype=torch.float32,
    )

    previous_log_retention = None
    for crossing_idx in range(num_windows):
        decision_offset = crossing_idx * window_size
        application_offset = (crossing_idx + 1) * window_size
        valid_len = seq_len - application_offset
        assert valid_len > 0, f"valid_len: {valid_len} is not positive"
        pair_logits = (
            key_low_rank[:, :valid_len, :].float()
            * boundary_low_rank[
                :, decision_offset : decision_offset + valid_len, :
            ].float()
        ).sum(dim=-1)
        keep_logits = pair_logits * score_scale + initial_alpha_bias
        if key_bias is not None:
            keep_logits = keep_logits + key_bias[:, :valid_len]
        if noise is not None:
            keep_logits = keep_logits + noise[:, :valid_len, crossing_idx].float()
        keep_logits = keep_logits / tau
        crossing_log_retention = torch.nn.functional.logsigmoid(keep_logits)
        if previous_log_retention is None:
            current_log_retention = crossing_log_retention
        else:
            current_log_retention = (
                previous_log_retention[:, :valid_len] + crossing_log_retention
            )
        cumulative_log_retention[:, :valid_len, crossing_idx] = current_log_retention
        previous_log_retention = current_log_retention

    return cumulative_log_retention


def compute_multi_window_closed_values(
    cumulative_log_retention: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Return expected closed probability at the final query position.

    cumulative_log_retention is [batch * kv_heads, seq_len, num_windows].
    The output is [batch * kv_heads, seq_len].
    """
    page_batch, seq_len, num_windows = cumulative_log_retention.size()
    assert window_size > 0, f"window_size: {window_size} is not positive"
    assert num_windows > 0, f"num_windows: {num_windows} is not positive"

    key_idx = torch.arange(seq_len, device=cumulative_log_retention.device, dtype=torch.long)
    final_distance = seq_len - 1 - key_idx
    crossing_counts = final_distance // window_size
    active = crossing_counts > 0
    crossing_idx = torch.clamp(crossing_counts - 1, min=0, max=num_windows - 1)
    gather_idx = crossing_idx[None, :, None].broadcast_to(page_batch, seq_len, 1)
    log_retention = cumulative_log_retention.gather(dim=-1, index=gather_idx).squeeze(-1)
    closed_values = -torch.expm1(log_retention.float())
    closed_values = torch.clamp(closed_values, min=0.0, max=1.0)
    return torch.where(active[None, :], closed_values, torch.zeros_like(closed_values))


def dms_attn_train_mode(
    q_flash: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decision_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_idx: int,
    attn_scaling: float,
    window_size: int,
    train_attn_kwargs: dict[str, Any] = {},
    multi_window_params: dict[str, Any] | None = None,
    multi_window_read_metrics_enabled: bool = True,
    multi_window_read_metrics_grad_enabled: bool = False,
):
    """Perform eviction attention in training mode using FlexAttention with soft gating."""
    page_batch, seq_len_qf, gqa_factor, head_dim_qf = q_flash.size()
    batch, head_k, seq_len_k, head_dim_k = k.size()
    assert page_batch == batch * head_k, (
        f"page_batch: {page_batch} != batch * head_k: {batch * head_k}"
    )
    assert seq_len_qf == seq_len_k, f"seq_len_qf: {seq_len_qf} != seq_len_k: {seq_len_k}"
    assert head_dim_qf == head_dim_k, f"head_dim_qf: {head_dim_qf} != head_dim_k: {head_dim_k}"

    seq_len = seq_len_k

    assert v.size() == k.size(), f"v: {v.size()} k: {k.size()}"

    assert decision_logits.size() == (batch, head_k, seq_len), (
        f"decision_logits.size: {decision_logits.size()} != (batch, head_k, seq_len): {(batch, head_k, seq_len)}"
    )
    assert attention_mask is None or attention_mask.ndim == 4, (
        f"attention_mask.ndim: {attention_mask.ndim} is not 4"
    )
    if attention_mask is not None:
        assert attention_mask.size(0) == batch, (
            f"attention_mask.size(0): {attention_mask.size(0)} != batch: {batch}"
        )
        assert attention_mask.size(1) in (1, head_k, head_k * gqa_factor), (
            f"attention_mask.size(1): {attention_mask.size(1)} is not 1, "
            f"head_k: {head_k}, or query heads: {head_k * gqa_factor}"
        )
        assert attention_mask.size(-2) in (1, seq_len_qf), (
            f"attention_mask.size(-2): {attention_mask.size(-2)} is not 1 "
            f"or seq_len_qf: {seq_len_qf}"
        )
        assert attention_mask.size(-1) == seq_len, (
            f"attention_mask.size(-1): {attention_mask.size(-1)} != seq_len: {seq_len}"
        )
    assert layer_idx >= 0, f"layer_idx: {layer_idx} is not >= 0"

    if multi_window_params is None:
        decision_logits = decision_logits.reshape(page_batch, seq_len)
        dms_mask_values = torch.nn.functional.logsigmoid(-decision_logits)
        multi_window_cumulative_log_retention = None
    else:
        multi_window_memory_reads_loss_enabled = multi_window_params.get(
            "memory_reads_loss_enabled",
            False,
        )
        if multi_window_params.get("gate_only"):
            fold = functools.partial(
                gate_only_cumulative_log_retention,
                keep_logit=multi_window_params["key_bias"],
                window_size=window_size,
            )
        else:
            scorer_key_features, scorer_decision_features = (
                compute_multi_window_scorer_features(multi_window_params)
            )
            fold = functools.partial(
                compute_multi_window_cumulative_log_retention_from_features,
                key_features=scorer_key_features,
                decision_features=scorer_decision_features,
                window_size=window_size,
                initial_alpha_bias=multi_window_params["initial_alpha_bias"],
                score_scale=multi_window_params["score_scale"],
                key_bias=multi_window_params.get("key_bias"),
            )
        multi_window_cumulative_log_retention = fold(
            noise=multi_window_params.get("noise"),
            tau=multi_window_params.get("tau", 1.0),
        )
        # the memory-reads hinge's evaluation temperature
        eval_tau = multi_window_params.get("memory_reads_eval_tau")
        if multi_window_cumulative_log_retention is None:
            dms_mask_values = torch.zeros((page_batch, seq_len), dtype=k.dtype, device=k.device)
            multi_window_closed_values = torch.zeros(
                (batch, head_k, seq_len), dtype=torch.float32, device=k.device
            )
            if multi_window_memory_reads_loss_enabled:
                local_interactions = _compute_local_attention_interactions(
                    seq_len=seq_len,
                    window_size=window_size,
                    device=k.device,
                )
                dense_interactions = _compute_dense_causal_interactions(
                    seq_len=seq_len,
                    device=k.device,
                )
                multi_window_memory_reads_loss = (
                    local_interactions / dense_interactions
                ).expand(batch)
            else:
                multi_window_memory_reads_loss = None
            if multi_window_read_metrics_enabled:
                multi_window_simulated_memory_reads = torch.zeros(
                    batch,
                    dtype=torch.float32,
                    device=k.device,
                )
                multi_window_simulated_attention_interactions = _compute_local_attention_interactions(
                    seq_len=seq_len,
                    window_size=window_size,
                    device=k.device,
                ).expand(batch)
            else:
                multi_window_simulated_memory_reads = None
                multi_window_simulated_attention_interactions = None
        else:
            dms_mask_values = None
            multi_window_closed_values = compute_multi_window_closed_values(
                cumulative_log_retention=multi_window_cumulative_log_retention,
                window_size=window_size,
            ).reshape(batch, head_k, seq_len)
            if multi_window_memory_reads_loss_enabled:
                page_memory_reads_loss = compute_multi_window_memory_reads_loss(
                    cumulative_log_retention=multi_window_cumulative_log_retention,
                    window_size=window_size,
                )
                if eval_tau is not None:
                    # the value is the evaluation rule's reads (no noise, the inference
                    # temperature), the gradient the noisy straight-through reads'
                    with torch.no_grad():
                        eval_reads = compute_multi_window_memory_reads_loss(
                            cumulative_log_retention=fold(noise=None, tau=eval_tau),
                            window_size=window_size,
                        )
                    page_memory_reads_loss = page_memory_reads_loss + (eval_reads - page_memory_reads_loss).detach()
                multi_window_memory_reads_loss = page_memory_reads_loss.reshape(
                    batch,
                    head_k,
                    *page_memory_reads_loss.shape[1:],
                ).mean(dim=1)
            else:
                multi_window_memory_reads_loss = None
            if multi_window_read_metrics_enabled:
                read_log_retention = (
                    multi_window_cumulative_log_retention
                    if multi_window_read_metrics_grad_enabled
                    else multi_window_cumulative_log_retention.detach()
                )
                (
                    page_simulated_memory_reads,
                    page_simulated_attention_interactions,
                ) = compute_multi_window_simulated_memory_reads(
                    cumulative_log_retention=read_log_retention,
                    window_size=window_size,
                )
                multi_window_simulated_memory_reads = (
                    page_simulated_memory_reads.reshape(batch, head_k).mean(dim=1)
                )
                multi_window_simulated_attention_interactions = (
                    page_simulated_attention_interactions.reshape(batch, head_k).mean(dim=1)
                )
            else:
                multi_window_simulated_memory_reads = None
                multi_window_simulated_attention_interactions = None
    k = k.reshape(page_batch, 1, seq_len, head_dim_k)
    v = v.reshape(page_batch, 1, seq_len, head_dim_k)

    q_flash = q_flash.transpose(1, 2)

    def score_mod(score, b, h, q_idx, k_idx):
        causal = q_idx >= k_idx
        within_sliding_window = q_idx - k_idx < window_size

        causal = causal.to(score.dtype)
        within_sliding_window = within_sliding_window.to(score.dtype)

        if multi_window_cumulative_log_retention is None:
            modified_score = within_sliding_window * score + (1 - within_sliding_window) * (
                dms_mask_values[b, k_idx] + score
            )
        else:
            distance = q_idx - k_idx
            active = distance >= window_size
            crossing_idx = distance // window_size - 1
            crossing_idx = torch.clamp(
                crossing_idx,
                min=0,
                max=multi_window_cumulative_log_retention.size(-1) - 1,
            )
            log_retention = multi_window_cumulative_log_retention[b, k_idx, crossing_idx]
            modified_score = torch.where(active, score + log_retention, score)

        masked_score = (1 - causal) * MASK_VALUE + causal * modified_score
        if attention_mask is not None:
            batch_idx = b // head_k
            kv_head_idx = b % head_k
            if attention_mask.size(1) == 1:
                mask_head_idx = 0
            elif attention_mask.size(1) == head_k:
                mask_head_idx = kv_head_idx
            else:
                mask_head_idx = kv_head_idx * gqa_factor + h
            mask_q_idx = q_idx if attention_mask.size(-2) != 1 else 0
            mask_value = attention_mask[batch_idx, mask_head_idx, mask_q_idx, k_idx]
            if attention_mask.dtype == torch.bool:
                masked_score = torch.where(
                    mask_value,
                    masked_score,
                    torch.full_like(masked_score, MASK_VALUE),
                )
            else:
                masked_score = masked_score + mask_value.to(score.dtype)
        return masked_score

    attn_output = torch.compile(flex_attention)(
        query=q_flash,
        key=k,
        value=v,
        score_mod=score_mod,
        scale=attn_scaling,
        enable_gqa=True,
        **train_attn_kwargs,
    )

    attn_output = attn_output.reshape(batch, head_k, gqa_factor, seq_len_qf, head_dim_qf).transpose(
        2, 3
    )

    if multi_window_params is None:
        multi_window_closed_values = None
        multi_window_memory_reads_loss = None
        multi_window_simulated_memory_reads = None
        multi_window_simulated_attention_interactions = None

    return (
        attn_output,
        multi_window_closed_values,
        multi_window_memory_reads_loss,
        multi_window_simulated_memory_reads,
        multi_window_simulated_attention_interactions,
    )


# =============================================================================
# Inference mode (Flash Attention + paged KV cache)
# =============================================================================

# flash_attn_with_kvcache supports head_dim <= 256; larger heads take the
# gathered-cache bmm path
FLASH_ATTN_MAX_HEAD_DIM = 256


def _gather_paged_kv(
    q: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    cache_seqlens: torch.Tensor,
    causal: bool,
    block_table: torch.Tensor,
    length_bound_fn: Callable[[], int] | None,
):
    """Block-table columns up to a host-side length bound, gathered into
    contiguous keys/values [page_batch, bound_len, head_dim], and the
    invalid-key mask [page_batch, 1, seq_len_q | 1, bound_len] (unallocated
    tail, and keys after the query under flash's end-aligned causality:
    query i sits at position cache_seqlens - seq_len_q + i). `length_bound_fn`
    supplies the bound without a device sync (falls back to
    cache_seqlens.max(), which syncs); after freeze_for_graph_decode the bound
    is the frozen horizon, so shapes are static and CUDA-graph-capturable."""
    page_batch, seq_len_q, _gqa_factor, head_dim = q.size()
    block_size = k_blocks.size(1)
    if length_bound_fn is not None:
        bound = int(length_bound_fn())
    else:
        bound = int(cache_seqlens.max())
    bound = max(bound, 1)
    num_cols = (bound + block_size - 1) // block_size
    # unallocated columns are -1; clamp to a real page, contents are masked
    cols = block_table[:, :num_cols].to(torch.long).clamp(min=0)
    keys = k_blocks[cols][:, :, :, 0, :].reshape(page_batch, -1, head_dim)
    values = v_blocks[cols][:, :, :, 0, :].reshape(page_batch, -1, head_dim)

    kv_idx = torch.arange(keys.size(1), device=q.device)
    invalid = kv_idx[None, :] >= cache_seqlens[:, None].to(kv_idx.dtype)
    if causal:
        q_pos = (
            torch.arange(seq_len_q, device=q.device)[None, :]
            + cache_seqlens[:, None].to(kv_idx.dtype)
            - seq_len_q
        )
        invalid = invalid[:, None, :] | (kv_idx[None, None, :] > q_pos[:, :, None])
        invalid = invalid[:, None, :, :]
    else:
        invalid = invalid[:, None, None, :]
    return keys, values, invalid


def sdpa_attn_with_kvcache(
    q: torch.Tensor,  # [page_batch, seq_len_q, gqa_factor, head_dim]
    k_blocks: torch.Tensor,  # [num_blocks, block_size, 1, head_dim]
    v_blocks: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,  # [page_batch] int32
    causal: bool = True,
    softmax_scale: float | None = None,
    block_table: torch.Tensor | None = None,
    return_softmax_lse: bool = False,
    length_bound_fn: Callable[[], int] | None = None,
):
    """flash_attn_with_kvcache-compatible paged attention via dense gather +
    torch SDPA: the CONTROL path. At head_dim 512 SDPA has no fused kernel and
    takes the math backend (whole-cache clone, gqa head expansion, fp32
    copies), which dominates a decode step. Decoding uses mqa_attn_with_kvcache; this stays as the reference
    the equality test pins the fast path to, and serves the LSE (prefill
    combiner) request."""
    assert k is None and v is None, "appending via k/v is not supported"
    keys, values, invalid = _gather_paged_kv(
        q, k_blocks, v_blocks, cache_seqlens, causal, block_table, length_bound_fn
    )

    if not return_softmax_lse:
        # SDPA on the gathered states (fp32 accumulation inside the kernel)
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            keys[:, None],
            values[:, None],
            attn_mask=~invalid,
            scale=softmax_scale,
            enable_gqa=True,
        )
        # fully masked rows (rows with an empty cache) softmax to NaN
        return torch.nan_to_num(attn_output).transpose(1, 2)

    # LSE path (prefill combiner): manual fp32 math so the returned LSE is
    # exact and flash-shaped [page_batch, gqa, seq_len_q]
    scores = (
        torch.einsum("bsgd,bld->bgsl", q.float(), keys.float()) * softmax_scale
    )
    scores = scores.masked_fill(invalid, float("-inf"))
    softmax_lse = torch.logsumexp(scores, dim=-1)
    probs = torch.nan_to_num(torch.exp(scores - softmax_lse[..., None]))
    attn_output = torch.einsum("bgsl,bld->bsgd", probs, values.float()).to(q.dtype)
    return attn_output, softmax_lse


_bmm_out_dtype_supported: bool | None = None


def _bmm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with fp32 output. On CUDA torch.bmm(out_dtype=float32) reads the
    bf16 operands once and accumulates in fp32 (no fp32 copy of the cache);
    elsewhere (CPU tests, older torch) the operands are upcast."""
    global _bmm_out_dtype_supported
    if a.is_cuda and a.dtype != torch.float32 and _bmm_out_dtype_supported is not False:
        try:
            out = torch.bmm(a, b, out_dtype=torch.float32)
            if _bmm_out_dtype_supported is None:
                logger.info("mqa decode: bmm(out_dtype=fp32) available, no fp32 cache copy")
            _bmm_out_dtype_supported = True
            return out
        except (TypeError, RuntimeError):
            _bmm_out_dtype_supported = False
            logger.warning(
                "mqa decode: torch.bmm lacks out_dtype on this build; scores go "
                "through fp32 copies of the gathered cache (correct, slower)"
            )
    return torch.bmm(a.float(), b.float())


def mqa_attn_with_kvcache(
    q: torch.Tensor,  # [page_batch, seq_len_q, gqa_factor, head_dim]
    k_blocks: torch.Tensor,  # [num_blocks, block_size, 1, head_dim]
    v_blocks: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,  # [page_batch] int32
    causal: bool = True,
    softmax_scale: float | None = None,
    block_table: torch.Tensor | None = None,
    return_softmax_lse: bool = False,
    length_bound_fn: Callable[[], int] | None = None,
):
    """flash_attn_with_kvcache-compatible paged attention for heads flash
    cannot serve (head_dim > 256): the cache layer holds ONE KV head per page
    row, so the gqa query heads fold into the gemm rows and each layer-step
    is two batched matmuls over the gathered cache, no head expansion, no
    fp32 copy. Scores and softmax in fp32, probabilities in the value dtype
    for the value gemm (flash's precision). Same results as
    sdpa_attn_with_kvcache (the control)."""
    assert k is None and v is None, "appending via k/v is not supported"
    if return_softmax_lse:
        return sdpa_attn_with_kvcache(
            q, k_blocks, v_blocks, cache_seqlens=cache_seqlens, causal=causal,
            softmax_scale=softmax_scale, block_table=block_table,
            return_softmax_lse=True, length_bound_fn=length_bound_fn,
        )
    page_batch, seq_len_q, gqa_factor, head_dim = q.size()
    keys, values, invalid = _gather_paged_kv(
        q, k_blocks, v_blocks, cache_seqlens, causal, block_table, length_bound_fn
    )
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    rows = seq_len_q * gqa_factor
    scores = _bmm_fp32(q.reshape(page_batch, rows, head_dim), keys.transpose(1, 2))
    scores = scores * softmax_scale  # [page_batch, rows, bound_len]
    # invalid: [page_batch, 1, seq_len_q | 1, bound_len] -> per gemm row
    mask = invalid[:, 0, :, None, :].expand(-1, seq_len_q, gqa_factor, -1)
    scores = scores.masked_fill(mask.reshape(page_batch, rows, -1), float("-inf"))
    # fully masked rows (rows with an empty cache) softmax to NaN
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1))
    attn_output = torch.bmm(probs.to(values.dtype), values)
    return attn_output.reshape(page_batch, seq_len_q, gqa_factor, head_dim).to(q.dtype)


_warned_missing_flash_attn = False


def resolve_kvcache_attn_fn(head_dim: int, paged_layer, is_cuda: bool) -> Callable:
    """flash_attn_with_kvcache when usable (installed, CUDA inputs, head_dim
    within its cap), else the gathered-cache bmm fallback bound to the layer's
    decode_length_bound watermark. flash kernels are CUDA-only — on a box
    where the import succeeds, CPU tensors must still take the fallback.
    Falling back on CUDA because flash_attn is MISSING (rather than because
    head_dim exceeds its cap) makes inference timings unrepresentative, so
    that case warns loudly once."""
    if is_cuda and head_dim <= FLASH_ATTN_MAX_HEAD_DIM:
        if flash_attn_with_kvcache is not None:
            return flash_attn_with_kvcache
        global _warned_missing_flash_attn
        if not _warned_missing_flash_attn:
            _warned_missing_flash_attn = True
            logger.warning(
                "flash_attn_with_kvcache is unavailable; decoding head_dim "
                f"{head_dim} through the gathered-cache bmm fallback. Results "
                "are correct but timings and memory are NOT representative — "
                "do not benchmark this configuration."
            )
    return functools.partial(
        mqa_attn_with_kvcache,
        length_bound_fn=paged_layer.decode_length_bound,
    )


def dms_attn_eval_mode(
    new_q_flash: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    decisions: torch.Tensor,
    attention_mask: torch.Tensor | None,
    layer_idx: int,
    dms_cache: AtomCache,
    attn_scaling: float,
    flash_attn_fn: Callable | None = None,
    prefill_attn_fn: Callable = dms_run_prefill_flex,
    prefill_attn_fn_kwargs: dict = {},
    prefill_attend_out: dict | None = None,
):
    """Perform eviction attention in evaluation mode using flash attention or flex prefill."""
    assert decisions.dtype in (torch.int32, torch.long), (
        f"decisions.dtype: {decisions.dtype} is not int32 or long"
    )
    batch, head_k, new_seq_len, head_dim_k = new_k.size()
    page_batch, seq_len_qf, gqa_factor, head_dim_qf = new_q_flash.size()

    assert page_batch == batch * head_k, (
        f"page_batch: {page_batch} != batch * head_k: {batch * head_k}"
    )
    assert seq_len_qf == new_seq_len, f"seq_len_qf: {seq_len_qf} != new_seq_len: {new_seq_len}"
    assert head_dim_qf == head_dim_k, f"head_dim_qf: {head_dim_qf} != head_dim_k: {head_dim_k}"

    assert new_v.size() == new_k.size(), f"new_v: {new_v.size()} new_k: {new_k.size()}"

    assert decisions.size() == (batch, head_k, new_seq_len), (
        f"decisions.size: {decisions.size()} != (batch, head_k, new_seq_len): {(batch, head_k, new_seq_len)}"
    )
    assert attention_mask is None or attention_mask.ndim == 4, (
        f"attention_mask.ndim: {attention_mask.ndim} is not 4"
    )
    assert layer_idx >= 0, f"layer_idx: {layer_idx} is not >= 0"

    layer_cache: AtomCombinedCacheLayer = dms_cache[layer_idx]
    if flash_attn_fn is None:
        flash_attn_fn = resolve_kvcache_attn_fn(
            head_dim_k, layer_cache.paged_cache, new_q_flash.is_cuda
        )

    # a cache layer may score its cached tokens with the rope'd queries; a no-op
    # for every other cache layer
    observe_query = getattr(layer_cache, "dms_baseline_observe_query", None)
    # a fixed-rule baseline layer replaces the model's eviction decisions
    fixed_decisions = getattr(layer_cache, "dms_baseline_decisions", None)

    if layer_cache.is_inference_mode():
        if observe_query is not None:
            observe_query(new_q_flash, attn_scaling=attn_scaling, prefill=False)
        if fixed_decisions is not None:
            decisions = fixed_decisions(decisions)
        layer_cache.update(
            key_states=new_k,
            value_states=new_v,
            cache_kwargs={
                "eviction_info": decisions,
                "sequence_lengths": None,
                "cumulative_length": 1,
            },
        )

        attn_output = flash_attn_fn(
            new_q_flash,
            layer_cache.paged_cache.get_key_blocks(),
            layer_cache.paged_cache.get_value_blocks(),
            k=None,
            v=None,
            cache_seqlens=layer_cache.paged_cache.get_seq_lengths(),
            causal=True,
            softmax_scale=attn_scaling,
            block_table=layer_cache.paged_cache.get_block_table(),
        )

        attn_output = attn_output.reshape(batch, head_k, seq_len_qf, gqa_factor, head_dim_qf)

        return attn_output
    elif layer_cache.is_prefill_mode():
        if attention_mask is None:
            attention_mask = torch.ones((batch, 1, 1, new_seq_len), dtype=torch.bool).to(
                new_q_flash.device
            )
        attention_mask = attention_mask.to(torch.bool)
        assert attention_mask.ndim == 4, (
            f"attention_mask.ndim: {attention_mask.ndim} is not 4"
        )  # [batch, head or 1, q_seq_len, k_seq_len]

        attention_mask = attention_mask[:, 0, -1, -new_seq_len:]

        if observe_query is not None:
            observe_query(new_q_flash, attn_scaling=attn_scaling, prefill=True)
        if fixed_decisions is not None:
            decisions = fixed_decisions(decisions, attention_mask)

        if (
            prefill_attn_fn is dms_run_prefill_flex
            and getattr(flash_attn_fn, "func", None) is mqa_attn_with_kvcache
        ):
            # the gathered-cache fallback has no fused LSE kernel: a resumed
            # prefill chunk reads the paged cache inside its FlexAttention call
            prefill_attn_fn_kwargs = {**prefill_attn_fn_kwargs, "gather_paged": True}
        if prefill_attend_out is not None:
            prefill_attn_fn_kwargs = {**prefill_attn_fn_kwargs, "prefill_attend_out": prefill_attend_out}

        attention_output = prefill_attn_fn(
            q_flash=new_q_flash,
            keys=new_k,
            values=new_v,
            decisions=decisions,
            attn_mask=attention_mask,
            cache=layer_cache,
            attn_scaling=attn_scaling,
            flash_attn_fn=flash_attn_fn,
            **prefill_attn_fn_kwargs,
        )
        return attention_output
    else:
        raise ValueError(f"Invalid mode: {layer_cache.current_mode}")


# =============================================================================
# Inference mode, multi-window eviction
# =============================================================================

_compiled_flex_attention = None


def tree_attention(q_flash: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: BlockMask, attn_scaling: float):
    """Dense attention of a packed sequence under ``block_mask`` (a prompt
    and completions that each read the prompt and themselves): q_flash
    [batch * kv_heads, seq, gqa, head_dim], k / v [batch, kv_heads, seq,
    head_dim] -> [batch, kv_heads, seq, gqa, head_dim]."""
    batch, kv_heads, seq_len, head_dim = k.size()
    gqa = q_flash.size(2)
    # the chunked path's attention range: a step profile's attention (atom.extend_profile)
    with torch.profiler.record_function("chunked/attention"):
        out = _default_flex_attention_fn(q_flash.is_cuda)(
            q_flash.transpose(1, 2),
            k.reshape(batch * kv_heads, 1, seq_len, head_dim),
            v.reshape(batch * kv_heads, 1, seq_len, head_dim),
            block_mask=block_mask,
            scale=attn_scaling,
            enable_gqa=True,
        )
    return out.reshape(batch, kv_heads, gqa, seq_len, head_dim).transpose(2, 3)


def _default_flex_attention_fn(is_cuda: bool):
    global _compiled_flex_attention
    if not is_cuda:
        return flex_attention
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention)
    return _compiled_flex_attention


def _pack_left_padded(tensors: list[torch.Tensor], keep: torch.Tensor):
    """Left-pad-pack per-token tensors, dropping positions where keep is False.

    Returns packed tensors (padded length L + 1) and per-row kept counts.
    """
    page_batch, seq_len = keep.size()
    maintain_id = keep.to(torch.int64).cumsum(dim=1)
    counts = maintain_id[:, -1]
    space = seq_len + 1
    write_idx = space - counts[:, None] + maintain_id - 1
    write_idx = torch.where(keep, write_idx, torch.zeros_like(write_idx))

    packed = []
    for t in tensors:
        out = torch.zeros(
            (page_batch, space) + t.shape[2:], dtype=t.dtype, device=t.device
        )
        idx = write_idx.reshape((page_batch, seq_len) + (1,) * (t.ndim - 2)).expand_as(t)
        out.scatter_(1, idx, t)
        packed.append(out)
    return packed, counts


def dms_attn_eval_mode_multi_window(
    new_q_flash: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    layer_idx: int,
    dms_cache: AtomCache,
    attn_scaling: float,
    window_size: int,
    multi_window_params: dict[str, Any],
    flash_attn_fn: Callable | None = None,
    flex_attention_fn: Callable | None = None,
    flex_kernel_options: dict[str, Any] | None = None,
    prefill_attend_out: dict | None = None,
):
    """Multi-window eviction inference: exact flex prefill + paged flash decode."""
    from atom.cache_multi_window import AtomMultiWindowCacheLayer

    layer_cache = dms_cache[layer_idx]
    assert isinstance(layer_cache, AtomMultiWindowCacheLayer), (
        f"multi-window inference requires AtomMultiWindowCacheLayer, got {type(layer_cache)}"
    )
    if flash_attn_fn is None:
        flash_attn_fn = resolve_kvcache_attn_fn(new_k.size(-1), layer_cache, new_k.is_cuda)

    batch, head_k, seq_len, head_dim = new_k.size()
    _page_batch, seq_len_qf, gqa_factor, _head_dim_qf = new_q_flash.size()
    gate_only = multi_window_params.get("gate_only", False)
    key_low_rank, boundary_low_rank = (
        (None, None) if gate_only else compute_multi_window_scorer_features(multi_window_params)
    )

    if seq_len == 1 and layer_cache.next_pos > 0:
        layer_cache.decode_update(
            new_k=new_k,
            new_v=new_v,
            new_blr=boundary_low_rank,
            new_key_bias=multi_window_params.get("key_bias"),
        )
        attn_output = flash_attn_fn(
            new_q_flash,
            layer_cache.get_key_blocks(),
            layer_cache.get_value_blocks(),
            k=None,
            v=None,
            cache_seqlens=layer_cache.get_seq_lengths(),
            causal=True,
            softmax_scale=attn_scaling,
            block_table=layer_cache.get_block_table(),
        )
        return attn_output.reshape(batch, head_k, seq_len_qf, gqa_factor, head_dim)

    if layer_cache.next_pos > 0:
        return _multi_window_resumed_prefill(
            new_q_flash=new_q_flash,
            new_k=new_k,
            new_v=new_v,
            attention_mask=attention_mask,
            layer_cache=layer_cache,
            attn_scaling=attn_scaling,
            window_size=window_size,
            multi_window_params=multi_window_params,
            key_low_rank=key_low_rank,
            boundary_low_rank=boundary_low_rank,
            flex_attention_fn=flex_attention_fn,
            flex_kernel_options=flex_kernel_options,
        )

    # first prefill (prompts may be left padded to a common length)
    page_batch = batch * head_k
    device = new_k.device
    idx = torch.arange(seq_len, device=device, dtype=torch.int64)

    if attention_mask is not None:
        mask = attention_mask
        if mask.dtype != torch.bool:
            mask = mask > -1.0
        # the last query is never padding, so its row is the key-validity mask
        key_valid = mask[:, 0, -1, -seq_len:]
        lengths = key_valid.sum(-1).to(torch.int64)  # [batch]
        pad = seq_len - lengths
        # host sync; the mask is identical for every layer, so check once per
        # cache (the first eviction layer need not be layer 0 on hybrid models)
        if not getattr(dms_cache, "_mw_padding_checked", False):
            assert bool((key_valid == (idx[None, :] >= pad[:, None])).all()), (
                "multi-window inference requires contiguous left padding"
            )
            dms_cache._mw_padding_checked = True
    else:
        lengths = torch.full((batch,), seq_len, dtype=torch.int64, device=device)
        pad = torch.zeros((batch,), dtype=torch.int64, device=device)

    lengths_p = lengths[:, None].expand(batch, head_k).reshape(page_batch)
    pad_p = pad[:, None].expand(batch, head_k).reshape(page_batch)

    # eviction decisions run in row-local coordinates (local p = global - pad)
    src = torch.clamp(pad[:, None] + idx[None, :], max=seq_len - 1)
    key_bias = multi_window_params.get("key_bias")
    key_local = boundary_local = None
    if not gate_only:
        src_bh = src[:, None, :, None].expand(batch, head_k, seq_len, key_low_rank.size(-1))
        key_local, boundary_local = key_low_rank.gather(2, src_bh), boundary_low_rank.gather(2, src_bh)
    death_local, retention_local = compute_multi_window_inference_state(
        key_low_rank=key_local,
        boundary_low_rank=boundary_local,
        window_size=window_size,
        score_scale=multi_window_params["score_scale"],
        initial_alpha_bias=multi_window_params["initial_alpha_bias"],
        tau=multi_window_params["tau"],
        lengths=lengths_p,
        key_bias=None if key_bias is None else key_bias.gather(2, src[:, None, :].expand(batch, head_k, seq_len)),
        gate_only=gate_only,
    )
    if layer_cache.memory_stats_enabled:
        layer_cache.record_prefill_memory_stats(death_local, lengths_p, heads=head_k)

    # map back to global (padded) coordinates; padding is never visible
    local = idx[None, :] - pad_p[:, None]  # [P, L] local position of each slot
    real = local >= 0
    local_c = local.clamp(min=0)
    death = death_local.gather(1, local_c) + pad_p[:, None]
    log_retention = retention_local.gather(1, local_c)
    visible_until = torch.where(
        real, torch.clamp(death, max=seq_len), torch.zeros_like(death)
    )

    keys = new_k.reshape(page_batch, 1, seq_len, head_dim)
    values = new_v.reshape(page_batch, 1, seq_len, head_dim)

    # block mask (fully evicted / future blocks are skipped; a pad query
    # keeps its own key so no row is fully masked, its output is discarded)
    def mask_mod(b, h, q_idx, k_idx):
        return (q_idx >= k_idx) & ((q_idx < visible_until[b, k_idx]) | (k_idx == q_idx))

    block_mask = create_block_mask(
        mask_mod,
        B=page_batch,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        _compile=new_k.is_cuda,
    )

    if flex_attention_fn is None:
        flex_attention_fn = _default_flex_attention_fn(new_k.is_cuda)
    flex_kwargs = {}
    if flex_kernel_options is not None:
        flex_kwargs["kernel_options"] = flex_kernel_options
    attend = functools.partial(
        _multi_window_prefill_attend,
        flex_attention_fn=flex_attention_fn,
        keys=keys,
        values=values,
        block_mask=block_mask,
        attn_scaling=attn_scaling,
        flex_kwargs=flex_kwargs,
        batch=batch,
        head_k=head_k,
    )
    attn_output = attend(new_q_flash)
    if prefill_attend_out is not None:
        prefill_attend_out["attend"] = attend

    keep = real & (death >= seq_len)
    # the key-side keep logits travel with their keys (global padded coordinates),
    # unless they have decided (gate_only)
    key_bias = None if gate_only else key_bias
    to_pack = [
        new_k.reshape(page_batch, seq_len, head_dim),
        new_v.reshape(page_batch, seq_len, head_dim),
        log_retention,
        local.to(torch.int32),
    ]
    if key_bias is not None:
        to_pack.append(key_bias.reshape(page_batch, seq_len).float())
    packed, counts = _pack_left_padded(to_pack, keep=keep)
    packed_k, packed_v, packed_retention, packed_pos = packed[:4]
    packed_kb = packed[4] if key_bias is not None else None
    space = seq_len + 1
    layer_cache.prefill_pack(
        key_states=packed_k.reshape(batch, head_k, space, head_dim),
        value_states=packed_v.reshape(batch, head_k, space, head_dim),
        log_retention=packed_retention.reshape(batch, head_k, space),
        orig_pos=packed_pos.reshape(batch, head_k, space),
        sequence_lengths=counts.reshape(batch, head_k).to(torch.int32),
        true_lengths=lengths[:, None].expand(batch, head_k),
        key_bias=None if packed_kb is None else packed_kb.reshape(batch, head_k, space),
    )
    return attn_output


def _multi_window_prefill_attend(
    new_q_flash: torch.Tensor,
    *,
    flex_attention_fn: Callable,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_mask: BlockMask,
    attn_scaling: float,
    flex_kwargs: dict[str, Any],
    batch: int,
    head_k: int,
) -> torch.Tensor:
    """The multi-window first prefill's attention for flash-layout queries
    [page_batch, L, gqa, head_dim] -> [batch, head_k, L, gqa, head_dim]."""
    _page_batch, seq_len, gqa_factor, head_dim = new_q_flash.size()
    attn_output = flex_attention_fn(
        query=new_q_flash.transpose(1, 2),  # [page_batch, gqa, L, head_dim]
        key=keys,
        value=values,
        block_mask=block_mask,
        scale=attn_scaling,
        enable_gqa=True,
        **flex_kwargs,
    )
    return attn_output.reshape(batch, head_k, gqa_factor, seq_len, head_dim).transpose(2, 3)


def _multi_window_resumed_prefill(
    new_q_flash: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    layer_cache,
    attn_scaling: float,
    window_size: int,
    multi_window_params: dict[str, Any],
    key_low_rank: torch.Tensor,
    boundary_low_rank: torch.Tensor,
    flex_attention_fn: Callable | None,
    flex_kernel_options: dict[str, Any] | None,
):
    """A later chunk of an exact chunked prefill (driver: prefill_in_chunks).

    The memory holds the tokens retained so far with enforcement-ready
    accumulators. The chunk's own tokens are decided as in a first prefill,
    in chunk-local coordinates (their crossings and boundaries are inside the
    chunk); the tokens in memory are carried through the chunk by
    advance_multi_window_carried_state. One FlexAttention call attends over
    [memory, chunk] with per-token death positions, then the memory is
    rewritten to the retained set, so the peak is the chunk's activations plus
    the retained memory. Rows of a left-padded batch may start inside the
    chunk: their memory is empty and their padding is masked; rows that
    started earlier have no padding here (the driver checks contiguity).
    """
    batch, head_k, seq_len, head_dim = new_k.size()
    gqa_factor = new_q_flash.size(2)
    page_batch = batch * head_k
    device = new_k.device
    gate_only = multi_window_params.get("gate_only", False)
    assert seq_len % window_size == 0, (
        f"a resumed prefill chunk ({seq_len} tokens) must be a multiple of "
        f"window_size {window_size}"
    )
    assert not layer_cache.memory_stats_enabled, (
        "memory-event statistics need a single-shot prefill"
    )
    idx = torch.arange(seq_len, device=device, dtype=torch.int64)

    if attention_mask is not None:
        mask = attention_mask
        if mask.dtype != torch.bool:
            mask = mask > -1.0
        lengths = mask[:, 0, -1, -seq_len:].sum(-1).to(torch.int64)  # [batch]
    else:
        lengths = torch.full((batch,), seq_len, dtype=torch.int64, device=device)
    pad = seq_len - lengths
    lengths_p = lengths[:, None].expand(batch, head_k).reshape(page_batch)
    pad_p = pad[:, None].expand(batch, head_k).reshape(page_batch)
    start = layer_cache.true_lengths.to(torch.int64)  # [page_batch] tokens so far

    # the chunk's own tokens, in chunk-local row coordinates
    src = torch.clamp(pad[:, None] + idx[None, :], max=seq_len - 1)
    key_local = boundary_local = None
    if not gate_only:
        rank = key_low_rank.size(-1)
        src_bh = src[:, None, :, None].expand(batch, head_k, seq_len, rank)
        key_local, boundary_local = key_low_rank.gather(2, src_bh), boundary_low_rank.gather(2, src_bh)
    key_bias = multi_window_params.get("key_bias")  # [batch, head_k, L], every crossing
    death_local, retention_local = compute_multi_window_inference_state(
        key_low_rank=key_local,
        boundary_low_rank=boundary_local,
        window_size=window_size,
        score_scale=multi_window_params["score_scale"],
        initial_alpha_bias=multi_window_params["initial_alpha_bias"],
        tau=multi_window_params["tau"],
        lengths=lengths_p,
        key_bias=None if key_bias is None else key_bias.gather(2, src[:, None, :].expand(batch, head_k, seq_len)),
        gate_only=gate_only,
    )
    local = idx[None, :] - pad_p[:, None]
    real = local >= 0
    local_c = local.clamp(min=0)
    death = death_local.gather(1, local_c) + pad_p[:, None]
    log_retention = retention_local.gather(1, local_c)
    visible_until = torch.where(
        real, torch.clamp(death, max=seq_len), torch.zeros_like(death)
    )

    # the tokens in memory, carried through the chunk
    # (gathered straight into the FlexAttention inputs: at most two copies of
    # one layer's memory are alive, one while attending)
    carried_k, carried_v, carried_valid = gather_paged_prefix(layer_cache, bucket=seq_len)
    width = carried_valid.size(1)
    keys = torch.cat([carried_k, new_k.reshape(page_batch, 1, seq_len, head_dim)], dim=2)
    del carried_k
    values = torch.cat([carried_v, new_v.reshape(page_batch, 1, seq_len, head_dim)], dim=2)
    del carried_v
    layer_cache._ensure_metadata_capacity(width)
    carried_features = keys[:, 0, :width]
    carried_death, carried_retention = advance_multi_window_carried_state(
        key_features=carried_features,
        boundary_low_rank=None if gate_only else boundary_local.reshape(page_batch, seq_len, rank),
        log_retention=layer_cache.log_retention[:, :width],
        orig_pos=layer_cache.orig_pos[:, :width],
        start=start,
        window_size=window_size,
        score_scale=multi_window_params["score_scale"],
        initial_alpha_bias=multi_window_params["initial_alpha_bias"],
        tau=multi_window_params["tau"],
        key_bias=None if key_bias is None or gate_only else layer_cache.key_bias[:, :width],
        gate_only=gate_only,
    )
    carried_visible = torch.where(
        carried_valid,
        torch.clamp(carried_death - start[:, None], max=seq_len),
        torch.zeros_like(carried_death),
    )
    visible_until = torch.cat([carried_visible, visible_until], dim=1)

    # chunk keys sit after the memory; a pad query keeps its own key. The
    # width is a tensor so the compiled mask does not specialise on it
    width_t = torch.tensor(width, device=device)

    def mask_mod(b, h, q_idx, k_idx):
        k_new = k_idx - width_t
        return (q_idx >= k_new) & ((q_idx < visible_until[b, k_idx]) | (k_new == q_idx))

    block_mask = create_block_mask(
        mask_mod,
        B=page_batch,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=width + seq_len,
        device=device,
        _compile=new_k.is_cuda,
    )
    if flex_attention_fn is None:
        flex_attention_fn = _default_flex_attention_fn(new_k.is_cuda)
    flex_kwargs = {}
    if flex_kernel_options is not None:
        flex_kwargs["kernel_options"] = flex_kernel_options
    attn_output = flex_attention_fn(
        query=new_q_flash.transpose(1, 2),
        key=keys,
        value=values,
        block_mask=block_mask,
        scale=attn_scaling,
        enable_gqa=True,
        **flex_kwargs,
    )
    attn_output = attn_output.reshape(
        batch, head_k, gqa_factor, seq_len, head_dim
    ).transpose(2, 3)

    keep = real & (death >= seq_len)
    key_bias = None if gate_only else key_bias
    to_pack = [
        new_k.reshape(page_batch, seq_len, head_dim),
        new_v.reshape(page_batch, seq_len, head_dim),
        log_retention,
        (local + start[:, None]).to(torch.int32),
    ]
    if key_bias is not None:
        to_pack.append(key_bias.reshape(page_batch, seq_len).float())
    packed, counts = _pack_left_padded(to_pack, keep=keep)
    packed_k, packed_v, packed_retention, packed_pos = packed[:4]
    packed_kb = packed[4] if key_bias is not None else None
    space = seq_len + 1
    layer_cache.prefill_extend(
        carried_keys=keys[:, 0, :width],
        carried_values=values[:, 0, :width],
        carried_keep=carried_valid & (carried_death == NEVER_EVICTED),
        carried_log_retention=carried_retention,
        key_states=packed_k.reshape(batch, head_k, space, head_dim),
        value_states=packed_v.reshape(batch, head_k, space, head_dim),
        log_retention=packed_retention.reshape(batch, head_k, space),
        orig_pos=packed_pos.reshape(batch, head_k, space),
        sequence_lengths=counts.reshape(batch, head_k).to(torch.int32),
        added_lengths=lengths[:, None].expand(batch, head_k),
        key_bias=None if packed_kb is None else packed_kb.reshape(batch, head_k, space),
    )
    return attn_output
