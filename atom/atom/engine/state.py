# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-window survival maths shared by the HF eval path and the engine:
the decisions of a prefill chunk's own tokens, the carry of the tokens in
memory through a chunk, and the one-shot (gate-only) retention."""

import math

import torch

LOG_HALF = math.log(0.5)
NEVER_EVICTED = 2**31 - 1
CARRY_SLICE_BYTES = 64 << 20  # an fp32 [rows, slice, rank] transient of the carried tokens' scoring


def gate_only_log_retention(keep_logit: torch.Tensor, tau: float) -> torch.Tensor:
    """One-shot eviction: a key's one retention decision, made at production and
    enforced at its first crossing. A tie keeps the key."""
    keep_logit = keep_logit.float()
    return torch.nn.functional.logsigmoid(torch.where(keep_logit == 0.0, 1e-6, keep_logit) / tau)


def compute_multi_window_inference_state(
    key_low_rank: torch.Tensor | None,  # [batch, heads, L, rank]
    boundary_low_rank: torch.Tensor | None,  # [batch, heads, L, rank]
    window_size: int,
    score_scale: float,
    initial_alpha_bias: float,
    tau: float,
    lengths: torch.Tensor | None = None,  # [batch * heads] true length per row
    key_bias: torch.Tensor | None = None,  # [batch, heads, L] keep logits per key
    gate_only: bool = False,  # dms_multi_window_gate_only: no features, key_bias the whole keep logit
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard multi-window survival for a prefill of arbitrary length.

    Inputs are row-local: feature index p is sequence position p of that row.
    `lengths` gives each flattened row's true length (default: full L); only
    crossings landing at positions <= length - 1 apply.

    Returns per flattened batch/head:
    - death: [P, L] first position whose query can no longer read the token
      (NEVER_EVICTED if it survives every crossing landing inside the prefill)
    - log_retention: [P, L] cumulative log-retention over the applied crossings
      plus the pending delta from each token's latest decision boundary inside
      the prompt (score-at-production: that delta is enforced at the token's
      next crossing, during decode)
    """
    if gate_only:
        batch, heads, seq_len = key_bias.size()
        retention = gate_only_log_retention(key_bias, tau).reshape(batch * heads, seq_len)
        key_idx = torch.arange(seq_len, device=key_bias.device, dtype=torch.int64)[None, :]
        last = seq_len - 1 if lengths is None else lengths.reshape(-1, 1).to(torch.int64) - 1
        first_crossing = key_idx + window_size
        death = torch.where(
            (retention < LOG_HALF) & (first_crossing <= last), first_crossing, NEVER_EVICTED
        )
        return death, torch.where(key_idx <= last, retention, torch.zeros_like(retention))
    batch, heads, seq_len, rank = key_low_rank.size()
    page_batch = batch * heads
    klr = key_low_rank.reshape(page_batch, seq_len, rank)
    blr = boundary_low_rank.reshape(page_batch, seq_len, rank)
    kb = None if key_bias is None else key_bias.reshape(page_batch, seq_len).float()
    lengths_col = None
    if lengths is not None:
        lengths_col = lengths.reshape(page_batch, 1).to(torch.int64)

    death = torch.full(
        (page_batch, seq_len), NEVER_EVICTED, dtype=torch.int64, device=klr.device
    )
    log_retention = torch.zeros(
        (page_batch, seq_len), dtype=torch.float32, device=klr.device
    )

    num_windows = (seq_len - 1) // window_size
    previous = None
    for crossing_idx in range(num_windows):
        decision_offset = crossing_idx * window_size
        application_offset = (crossing_idx + 1) * window_size
        valid_len = seq_len - application_offset
        key_idx = torch.arange(valid_len, device=klr.device, dtype=torch.int64)
        scores = (
            klr[:, :valid_len].float()
            * blr[:, decision_offset : decision_offset + valid_len].float()
        ).sum(-1) * score_scale + initial_alpha_bias
        if kb is not None:
            scores = scores + kb[:, :valid_len]
        crossing_log_retention = torch.nn.functional.logsigmoid(scores / tau)
        if lengths_col is not None:
            crossing_valid = key_idx[None, :] + application_offset <= lengths_col - 1
            crossing_log_retention = torch.where(
                crossing_valid,
                crossing_log_retention,
                torch.zeros_like(crossing_log_retention),
            )
        if previous is None:
            current = crossing_log_retention
        else:
            current = previous[:, :valid_len] + crossing_log_retention
        previous = current
        log_retention[:, :valid_len] = current

        newly_dead = (current < LOG_HALF) & (
            death[:, :valid_len] == NEVER_EVICTED
        )
        death[:, :valid_len] = torch.where(
            newly_dead, key_idx[None, :] + application_offset, death[:, :valid_len]
        )

    # pending decision: every live token's latest boundary at or before
    # length - 1 (position k + floor((length - 1 - k) / W) * W, always inside
    # the last window) has been scored but its crossing lands after the
    # prefill; its delta rides in the accumulator until enforced at decode
    all_idx = torch.arange(seq_len, device=klr.device, dtype=torch.int64)
    last = (
        lengths_col - 1
        if lengths_col is not None
        else torch.full((page_batch, 1), seq_len - 1, dtype=torch.int64, device=klr.device)
    )
    pending_boundary = all_idx[None, :] + torch.div(
        (last - all_idx[None, :]).clamp(min=0), window_size, rounding_mode="floor"
    ) * window_size
    blr_pending = blr.gather(
        1, pending_boundary.clamp(max=seq_len - 1)[:, :, None].expand(-1, -1, rank)
    )
    pending_scores = (klr.float() * blr_pending.float()).sum(
        -1
    ) * score_scale + initial_alpha_bias
    if kb is not None:
        pending_scores = pending_scores + kb
    pending_delta = torch.nn.functional.logsigmoid(pending_scores / tau)
    token_valid = all_idx[None, :] <= last
    log_retention = log_retention + torch.where(
        token_valid, pending_delta, torch.zeros_like(pending_delta)
    )
    return death, log_retention


def carry_slice(rows: int, rank: int, chunk: int) -> int:
    """Tokens in memory scored at once (advance_multi_window_carried_state's default):
    at least the chunk's length, and as many as fit an fp32 [rows, slice, rank]
    transient in CARRY_SLICE_BYTES."""
    return max(chunk, CARRY_SLICE_BYTES // (4 * rows * max(rank, 1)), 1)


def advance_multi_window_carried_state(
    key_features: torch.Tensor | None,  # [P, M, rank] features of the tokens in memory
    boundary_low_rank: torch.Tensor | None,  # [P, C, rank] decision features of the chunk
    log_retention: torch.Tensor,  # [P, M] float32, enforcement-ready
    orig_pos: torch.Tensor,  # [P, M] row-local positions
    start: torch.Tensor,  # [P] row-local position of the chunk's first token
    window_size: int,
    score_scale: float,
    initial_alpha_bias: float,
    tau: float,
    token_slice: int | None = None,
    key_bias: torch.Tensor | None = None,  # [P, M] the tokens' key-side keep logits
    gate_only: bool = False,  # dms_multi_window_gate_only: the accumulators are final
    chunk_len: int | None = None,  # gate_only: the chunk's length (default: a multiple of the window)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry retained tokens through a prefill chunk of C tokens (any length),
    replaying the decode step at every position of the chunk a token meets:
    token k meets b_j = b_0 + j * window < start + C, b_0 the first position
    >= start congruent to k. At b_j the accumulator, which already
    holds the delta scored at b_j - window (score-at-production), is enforced;
    then the boundary feature of b_j scores the token for its next crossing
    (with ``key_bias``, its key-side keep logit added at every crossing).
    Every decision feature a carried token needs is therefore inside the chunk.

    Returns per token the row-local death position (NEVER_EVICTED if it
    survives the chunk) and the accumulator after the chunk, which carries the
    pending delta of the token's latest boundary as the cache stores it.
    Slots beyond a row's length are computed and must be masked by the caller.
    The token axis is processed `token_slice` slots at a time (default
    carry_slice: at least C, and as many as fit an fp32 [P, slice, rank]
    transient in CARRY_SLICE_BYTES), so the transient is bounded whatever the
    memory, and a short chunk does not walk its memory a few tokens at a time.
    Each token's maths is its own: the slices change no bit.

    With ``gate_only`` nothing is scored: a token still in memory with a closing
    accumulator has not met its first crossing, the first position >= start
    congruent to it, and dies there if that lies inside the chunk (the
    features are not read).
    """
    if gate_only:
        start = start.to(torch.int64)[:, None]
        first_crossing = start + torch.remainder(orig_pos.to(torch.int64) - start, window_size)
        dies = log_retention < LOG_HALF
        if chunk_len is not None:
            dies = dies & (first_crossing < start + chunk_len)
        return torch.where(dies, first_crossing, NEVER_EVICTED), log_retention.float()
    page_batch, num_tokens, rank = key_features.size()
    chunk_len = boundary_low_rank.size(1)
    # a token meets ceil(C / window) or one fewer boundaries; only a ragged
    # chunk needs the per-token check
    ragged = chunk_len % window_size != 0
    token_slice = token_slice or carry_slice(page_batch, rank, chunk_len)
    death = torch.full(
        (page_batch, num_tokens), NEVER_EVICTED, dtype=torch.int64, device=orig_pos.device
    )
    log_retention = log_retention.float().clone()
    start = start.to(torch.int64)[:, None]
    blr = boundary_low_rank.float()
    rows = torch.arange(page_batch, device=orig_pos.device)[:, None]
    for lo in range(0, num_tokens, token_slice):
        hi = min(lo + token_slice, num_tokens)
        features = key_features[:, lo:hi].float()
        current = log_retention[:, lo:hi]
        first = torch.remainder(orig_pos[:, lo:hi].to(torch.int64) - start, window_size)
        for crossing_idx in range(-(-chunk_len // window_size)):
            boundary = first + crossing_idx * window_size  # chunk index of b_j
            newly_dead = (current < LOG_HALF) & (death[:, lo:hi] == NEVER_EVICTED)
            if ragged:
                meets = boundary < chunk_len
                newly_dead = newly_dead & meets
                boundary = boundary.clamp(max=chunk_len - 1)
            death[:, lo:hi] = torch.where(newly_dead, boundary + start, death[:, lo:hi])
            decision = blr[rows, boundary]  # [P, slice, rank]
            scores = (features * decision).sum(-1) * score_scale + initial_alpha_bias
            if key_bias is not None:
                scores = scores + key_bias[:, lo:hi].float()
            delta = torch.nn.functional.logsigmoid(scores / tau)
            current = torch.where(meets, current + delta, current) if ragged else current + delta
        log_retention[:, lo:hi] = current
    return death, log_retention
