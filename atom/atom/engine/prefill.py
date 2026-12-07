# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact multi-window prefill against the shared pool, one chunk at a time,
chunks of any length.

The chunk's own tokens are decided as in a single-shot prefill (their
crossings and boundaries lie inside the chunk); the tokens in memory are
carried through the chunk, meeting every boundary congruent to their
position. One FlexAttention call attends over [memory, chunk] with each key
visible until its death, read through the rows' slots, the memory in position
order (as a single-shot prefill lays it out). Then the memory keeps its
survivors in their slots (their evicted tokens drop their holds), the chunk's
survivors take fresh slots, and each row is laid out again in bucket order for
the position after the chunk (atom.engine.decode). With `fused`, the
chunk's decisions and the carry are one launch each on CUDA (atom.engine.fused:
bit for bit the torch maths).
"""

import functools

import torch
import torch.nn.attention.flex_attention as _flex_module
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from atom.engine import fused as fused_engine
from atom.engine.decode import _write_slots, locate, write_rows
from atom.engine.pool import PagePool
from atom.engine.state import (
    NEVER_EVICTED,
    advance_multi_window_carried_state,
    compute_multi_window_inference_state,
)

_compiled_flex = None
# the main Triton kernel for every chunk length: below 128 queries torch would
# pick its decode kernel, whose default tiles need not divide the block mask's
_MAIN_KERNEL = ({"BACKEND": "TRITON"} if "BACKEND" in getattr(getattr(_flex_module, "FlexKernelOptions", None), "__annotations__", {})
                else {"FORCE_USE_FLEX_ATTENTION": True})


def _flex(is_cuda: bool):
    global _compiled_flex
    if not is_cuda:
        return flex_attention
    if _compiled_flex is None:
        _compiled_flex = functools.partial(torch.compile(flex_attention), kernel_options=_MAIN_KERNEL)
    return _compiled_flex


def prefill_chunk(
    pool: PagePool,
    table: torch.Tensor,  # [table rows, cols] int32, one layer's
    lengths: torch.Tensor,  # [table rows] int32
    heads: torch.Tensor,  # [table rows] int32
    rows: torch.Tensor,  # [n] the table rows of the chunk's (request, KV head) pairs
    start: int,  # tokens before the chunk (the same for every row)
    q: torch.Tensor,  # [n, gqa, C, head_dim] post-RoPE queries
    k: torch.Tensor,  # [n, C, head_dim] post-RoPE keys (the qk scorer's key features)
    v: torch.Tensor,
    feature: torch.Tensor | None,  # [n, C, head_dim] decision features (None under gate_only)
    key_bias: torch.Tensor | None,  # [n, C] key-side keep logits (gate_only: the whole keep logit)
    *,
    scale: float,
    window: int,
    score_scale: float,
    initial_alpha_bias: float,
    tau: float,
    gate_only: bool = False,
    fused: bool = False,
    longest: int | None = None,
) -> torch.Tensor:
    """One prefill chunk: returns its attention output [n, gqa, C, head_dim] and
    leaves the rows' memory as it stands after the chunk. `longest`: the rows' longest
    memory before the chunk when the caller has read it (else it is read here, a host
    synchronization)."""
    n, chunk, head_dim = k.shape
    size = pool.page_size
    device = k.device
    scorer = dict(window_size=window, score_scale=score_scale, initial_alpha_bias=initial_alpha_bias, tau=tau)
    if fused:
        death, retention = fused_engine.chunk_state(k, feature, key_bias, window=window, score_scale=score_scale,
                                                    initial_alpha_bias=initial_alpha_bias, tau=tau, gate_only=gate_only)
    else:
        death, retention = compute_multi_window_inference_state(
            key_low_rank=None if gate_only else k[None],
            boundary_low_rank=None if gate_only else feature[None],
            key_bias=None if key_bias is None else key_bias[None],
            gate_only=gate_only,
            **scorer,
        )
    visible = torch.clamp(death, max=chunk)
    keys, values = k[:, None], v[:, None]
    width = 0
    if start > 0:
        # the memory, as wide as its longest row in whole pages, rounded to the
        # chunk's page count (distinct key lengths the compiled kernels see), in
        # position order (live entries first)
        bucket = max(-(-chunk // size), 1)
        cols = max(-(-(int(lengths[rows].max()) if longest is None else longest) // size), 1)
        width = -(-cols // bucket) * bucket * size
        entry = torch.arange(width, device=device).expand(n, width)
        page, off = locate(table[rows].long(), heads[rows].long(), entry, size)
        valid = entry < lengths[rows][:, None]
        page = torch.where(valid, page, pool.sink)
        order = torch.where(valid, pool.pos[pool.lists[page, off].long()], 2**31 - 1).argsort(dim=1)
        page, off = page.gather(1, order), off.gather(1, order)
        carried_slot = pool.lists[page, off]
        slot = carried_slot.long()
        carried_k, carried_v = pool.k[slot, 0, 0], pool.v[slot, 0, 0]
        carried_pos, carried_r = pool.pos[slot], pool.r[page, off]
        carried_bias = None if pool.bias is None else pool.bias[slot]
        if fused:
            carried_death, carried_r = fused_engine.carry_state(
                carried_k, feature, carried_r, carried_pos, start, chunk, carried_bias, window=window,
                score_scale=score_scale, initial_alpha_bias=initial_alpha_bias, tau=tau, gate_only=gate_only)
        else:
            carried_death, carried_r = advance_multi_window_carried_state(
                key_features=carried_k,
                boundary_low_rank=feature,
                log_retention=carried_r,
                orig_pos=carried_pos,
                start=torch.full((n,), start, device=device),
                key_bias=carried_bias,
                gate_only=gate_only,
                chunk_len=chunk,
                **scorer,
            )
        visible = torch.cat([torch.where(valid, torch.clamp(carried_death - start, max=chunk), 0), visible], dim=1)
        keys = torch.cat([carried_k[:, None], keys], dim=2)
        values = torch.cat([carried_v[:, None], values], dim=2)

    # a key is read by the queries from its own position until its death; the
    # width is a tensor so the compiled mask does not specialise on it
    width_t = torch.tensor(width, device=device)

    def mask_mod(b, h, q_idx, k_idx):
        k_new = k_idx - width_t
        return (q_idx >= k_new) & ((q_idx < visible[b, k_idx]) | (k_new == q_idx))

    block_mask = create_block_mask(mask_mod, B=n, H=None, Q_LEN=chunk, KV_LEN=width + chunk, device=device,
                                   _compile=k.is_cuda)
    out = _flex(k.is_cuda)(query=q, key=keys, value=values, block_mask=block_mask, scale=scale, enable_gqa=True)

    # the memory's survivors keep their slots (the evicted drop their holds), the
    # chunk's take fresh ones; each row laid out for the position after the chunk
    keep = death >= chunk
    pos = start + torch.arange(chunk, device=device, dtype=torch.int32).expand(n, chunk)
    fresh = pool.slots.take(keep)
    _write_slots(pool, fresh, k, v, pos, key_bias if pool.bias is not None else None, keep)
    entries = (fresh, retention, pos, keep)
    if start > 0:
        kept = valid & (carried_death == NEVER_EVICTED)
        pool.release(carried_slot, valid & ~kept)
        entries = tuple(torch.cat(pair, dim=1) for pair in zip((carried_slot, carried_r, carried_pos, kept), entries))
    write_rows(pool, table, lengths, heads, rows, *entries, torch.full((n,), start + chunk, device=device),
               window=window)
    return out
