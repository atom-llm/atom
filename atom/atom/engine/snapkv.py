# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SnapKV's prompt selection (arXiv 2404.14469) in plain torch, for the engines: the voting scores of the last
observation queries, the observation window force-kept, and each row's top-budget slots."""

import torch


def snapkv_scores(
    obs_q: torch.Tensor,  # [rows, W, gqa, head_dim] rope'd queries, last W real positions
    keys: torch.Tensor,  # [rows, L, head_dim] rope'd cached keys (slot j = real token j)
    lengths: torch.Tensor,  # [rows] valid slots per row
    attn_scaling: float,
    pool_kernel: int = 7,
) -> torch.Tensor:
    """SnapKV voting scores per cache slot, fp32, [rows, L].

    Per observation query: causal softmax over that row's valid slots
    (query i sits at slot lengths - W + i); scores are summed over the W
    queries and the query group, then 1-D max-pooled (stride 1, same
    padding) to keep clusters of high-attention tokens together.
    """
    rows, W, _gqa, _d = obs_q.size()
    L = keys.size(1)
    scores = torch.einsum("rwgd,rld->rwgl", obs_q.float(), keys.float()) * attn_scaling
    slot = torch.arange(L, device=keys.device)
    # slot k is visible to obs query i of row r iff k <= lengths[r] - W + i
    q_pos = lengths[:, None].to(slot.dtype) - W + torch.arange(W, device=keys.device)[None, :]
    invalid = slot[None, None, :] > q_pos[:, :, None]  # [rows, W, L]
    scores = scores.masked_fill(invalid[:, :, None, :], float("-inf"))
    scores = scores.softmax(dim=-1).nan_to_num(0.0).sum(dim=(1, 2))  # [rows, L]
    scores = torch.nn.functional.max_pool1d(
        scores[:, None], kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2
    )[:, 0]
    return scores


def row_budgets(lengths: torch.Tensor, budget: int | None, budget_frac: float | None, obs_window: int) -> torch.Tensor:
    """Kept tokens per row [rows] at the compaction of prompts of `lengths` tokens: the fixed
    budget, or ceil(budget_frac * length), never below obs_window + 1 (the protected window
    always fits)."""
    assert (budget is None) != (budget_frac is None), "exactly one of budget / budget_frac"
    if budget is not None:
        return torch.full_like(lengths, budget)
    return torch.ceil(lengths.to(torch.float64) * budget_frac).to(lengths.dtype).clamp(min=obs_window + 1)


def keep_mask(scores: torch.Tensor, lengths: torch.Tensor, budgets: torch.Tensor, obs_window: int) -> torch.Tensor:
    """[rows, L] the slots each row keeps: its last obs_window valid slots, then the highest
    scores, up to its budget (slot j = real token j)."""
    rows, L = scores.shape
    slot = torch.arange(L, device=scores.device)
    valid = slot[None, :] < lengths[:, None]
    in_window = slot[None, :] >= (lengths[:, None] - obs_window)
    scores = scores.masked_fill(valid & in_window, float("inf")).masked_fill(~valid, float("-inf"))
    width = min(int(budgets.max()), L)
    pick = scores.topk(width, dim=-1).indices
    rank = torch.arange(width, device=scores.device)
    kept = valid.gather(1, pick) & (rank[None, :] < budgets[:, None])
    return torch.zeros(rows, L, dtype=torch.bool, device=scores.device).scatter_(1, pick, kept)
