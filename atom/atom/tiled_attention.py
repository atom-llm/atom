# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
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

"""Flash-class attention with a banded per-key bias (the "tiled" formulation
of atom.chunked_training.chunked_dms_attention).

The multi-window retention bias of key s seen by local query q is a step
function of the query: table[s, (q + residue[s]) // W], where residue[s] in
[0, W) is the key's distance to the chunk start modulo the window W (carried
slot: (chunk_start - orig_pos) % W; in-chunk key k: (-k) % W, the table row
shifted by ceil(k / W)). Inside a block of at most W contiguous queries
starting at q0 the band index takes at most two values, so for a
(query block, key) tile

    bias(q, s) = t0[s] if q < thr[s] else t1[s]
    j0 = (q0 + residue[s]) // W,  thr[s] = (j0 + 1) * W - residue[s]
    t0 = table[s, j0],            t1 = table[s, min(j0 + 1, J - 1)]

A tile holds a block of queries for all G query heads of one KV head (rows
q * G + g), so each key and value row and these per-key constants load once
for the G heads; per score element the bias costs a compare, a select and an
add.

Visibility: key s is visible to query q iff query_valid[q] and q >= key_pos[s].
Keys are laid out as concat(carried, chunk), per page as a rectangle, or on one
flat axis every page's carried keys at its own length and then every page's
chunk keys; a carried key's position is -1
(visible) or >= the number of queries (never), chunk key k's is k or >= the
number of queries. A query block therefore visits three key ranges: the
carried slots below key_limit[p], the chunk blocks wholly at or before its
first query, where every key is visible to all of its rows or to none (an
invisible key's bias becomes -inf once per key and tile), and the diagonal
chunk blocks, the only ones tested per element. Invalid query rows are
written as zeros with lse = -inf; the backward gives them (and rows with no
visible key) a log-sum-exp of +inf, so their probabilities are exactly zero.

Passes: one forward (out, lse under one table); a query-side backward (dQ,
and with a second table that table's attention's row statistics: its
log-sum-exp and delta' = rowsum(out' * dO) = sum_k P'_k dP_k, accumulated
online over the keys); a key-side backward on key-major [keys, rows] tiles
(dK, dV, and the table gradient: the tile's score gradient summed over the
queries on either side of thr; a key's band rises by at most one per query
block, so each key keeps the sums of its current and next band and stores a
band once its queries leave it). Every output element is written by one
program: exact and deterministic.

The kernels read the tables band-major ([J, keys]): inside a query block
from q0 a key's band is jb or jb + 1 (jb = q0 // W), so its two values come
from rows jb, jb + 1 and jb + 2, loads that depend on no other load. Query
blocks at or past a page's last valid query (right-padded rows) see nothing
and are skipped; the twin runs them, adding exact zeros.

tiled_straight_through_attention runs two tables over one layout: the value
and the query, key and value gradients are the attention under the first
table, the table gradient is the second table's attention's with the queries,
keys and values held constant (out = A(table) + A(soft) - sg(A(soft)) with
sg q, k, v inside A(soft)). The forward is the single-table forward, bit for
bit; the second table enters the backward only.

Two backends with one tile decomposition: Triton kernels (CUDA) and a
pure-PyTorch twin (any device, the executable specification the kernels are
tested against); only the key-side backward's keys per program differ
(KEY_BLOCK_K on the kernels, BLOCK_K on the twin: the same sums, regrouped). Rows with no visible key return zeros and lse = -inf.
"""

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # CPU-only installs: the PyTorch twin is the backend
    HAS_TRITON = False

BLOCK_Q = 32  # queries per tile of the forward and the query-side backward (rows: x the G query heads)
KEY_BLOCK_Q = 8  # queries per step of the key-side backward (rows: x the G query heads)
BLOCK_K = 64
# keys per program of the key-side backward (Triton): at 8 warps every warp sits along the keys of a
# dot that feeds another dot, so 128 keys are two warpgroups' 64 rows where 64 would be one
# warpgroup's rows held twice; the PyTorch twin keeps BLOCK_K there (its sums only regroup)
KEY_BLOCK_K = 128
WARPS = (8, 8, 8)  # forward, query-side backward, key-side backward
STAGES = (3, 3, 2)
# the kernels' loops named with their stage count, so every load of a step is pipelined (per-key
# and per-row values too, not only the products' operands); no change to what is computed
PIPELINE_LOADS = (True, True, True)
# the forward's and the query-side backward's programs launched last query block first (the most
# chunk keys first); no change to what a program computes
HEAVY_FIRST = False
# fp32 inputs take twice the shared memory per tile: three stages with pipelined loads need ~299 KB in
# fp32 against the H200's 227 KB, so 32-bit launches keep the key side's tiles and the stages the
# kernels had before the retile (no loop pipelining); 16-bit launches take the constants above
FP32_KEY_BLOCK_Q, FP32_KEY_BLOCK_K, FP32_STAGES = 32, 64, (3, 2, 2)
MIN_TRITON_BLOCK = 16  # tl.dot's lower bound on a block dimension
LOG2E = math.log2(math.e)


def _power_of_two_at_most(value: int) -> int:
    return 1 << (int(value).bit_length() - 1)


# =============================================================================
# PyTorch twin
# =============================================================================


def _key_ranges(num_q, num_k, capacity, q_start, block_q, block_k):
    """The key blocks the query block from q_start visits, as (start, stop,
    diagonal): the carried slots, the chunk blocks wholly at or before its
    first query, the diagonal chunk blocks."""
    ranges = [(start, min(start + block_k, capacity), False) for start in range(0, capacity, block_k)]
    open_blocks = (q_start + 1) // block_k
    causal_blocks = -(-min(q_start + block_q, num_q) // block_k)
    for block in range(causal_blocks):
        start = capacity + block * block_k
        ranges.append((start, min(start + block_k, num_k), block >= open_blocks))
    return ranges


def _tile_keys(residue, key_pos, in_range, keys, q_start, diagonal, window_size):
    """Per key of the slice ``keys``, for the query block from q_start: its
    band j0, threshold, causal position and whether the tile can see it
    (outside a diagonal tile: visible to every row or to none)."""
    res = residue[:, keys].long()
    j0 = (q_start + res) // window_size
    kpos = key_pos[:, keys].long()
    seen = in_range[:, keys] if diagonal else in_range[:, keys] & (kpos <= q_start)
    return j0, (j0 + 1) * window_size - res, kpos, seen


def _band_values(table, keys, j0, seen):
    """The table's two values per key at bands j0 and j0 + 1 (clamped), -inf
    for a key the tile cannot see."""
    rows = table[:, keys]
    t0 = rows.gather(2, j0.unsqueeze(-1)).squeeze(-1)
    t1 = rows.gather(2, torch.clamp(j0 + 1, max=table.size(2) - 1).unsqueeze(-1)).squeeze(-1)
    hidden = torch.full_like(t0, -torch.inf)
    return torch.where(seen, t0, hidden), torch.where(seen, t1, hidden)


def _logits(scores, offs_q, thr, b0, b1, kpos, diagonal):
    """[P, G, BQ, BK] scaled scores plus the band bias, -inf where a diagonal
    tile hides a key; and the side of thr each query falls on [P, BQ, BK]."""
    after = offs_q.view(1, -1, 1) >= thr.unsqueeze(1)
    logits = scores + torch.where(after, b1.unsqueeze(1), b0.unsqueeze(1)).unsqueeze(1)
    if diagonal:
        causal = offs_q.view(1, 1, -1, 1) >= kpos.view(kpos.size(0), 1, 1, -1)
        logits = logits.masked_fill(~causal, -torch.inf)
    return logits, after


def _in_range(num_k, capacity, key_limit):
    """[P, num_k]: the chunk keys and the carried slots below the key limit."""
    index = torch.arange(num_k, device=key_limit.device)
    return (index >= capacity) | (index < key_limit.long().unsqueeze(1))


def _page_bases(key_limit, num_k, num_chunk):
    """A flat key axis of num_k rows (every page's carried keys, the pages
    in order, then every page's num_chunk chunk keys): each page's first
    carried row, and its first chunk row minus its carried keys, [P] int64."""
    limit = key_limit.long()
    carried = limit.cumsum(0) - limit
    pages = torch.arange(limit.numel(), device=limit.device)
    return carried, num_k - (limit.numel() - pages) * num_chunk - limit


def _rectangle(tensors, key_limit, capacity, num_chunk):
    """Flat per-key tensors (keys, values, residues, key positions, tables)
    as rectangles [P, capacity + num_chunk, ...] (a slot without a key:
    zeros, never visible), with the slots that hold a key and their flat
    rows, each [P, capacity + num_chunk]."""
    index = torch.arange(capacity + num_chunk, device=key_limit.device)
    held = (index >= capacity) | (index < key_limit.long().unsqueeze(1))
    carried, chunk = _page_bases(key_limit, tensors[0].size(0), num_chunk)
    chunk = chunk + key_limit.long() - capacity
    rows = index + torch.where(index < capacity, carried.unsqueeze(1), chunk.unsqueeze(1))
    rows = torch.where(held, rows, torch.zeros_like(rows))
    padded = [torch.where(held.view(*held.shape, *([1] * (tensor.ndim - 1))), tensor[rows], 0) for tensor in tensors]
    # a key position at or past the queries is never visible
    padded[3].masked_fill_(~held, num_chunk)
    return padded, held, rows


def _reference_forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity,
                       window_size, scale, block_q, block_k):
    compute = torch.promote_types(q.dtype, torch.float32)
    num_pages, num_q, groups, head_dim = q.size()
    num_k = k.size(1)
    slots, chunk = key_pos[:, :capacity], key_pos[:, capacity:]
    assert bool(((slots == -1) | (slots >= num_q)).all()), "a carried key's position is -1 or >= num_q"
    local = torch.arange(num_k - capacity, device=key_pos.device)
    assert bool(((chunk == local) | (chunk >= num_q)).all()), "chunk key k's position is k or >= num_q"
    qc, kc, vc, tc = q.to(compute), k.to(compute), v.to(compute), table.to(compute)
    in_range = _in_range(num_k, capacity, key_limit)
    out = qc.new_zeros((num_pages, groups, num_q, head_dim))
    lse = qc.new_full((num_pages, groups, num_q), -torch.inf)
    for q_start in range(0, num_q, block_q):
        rows = slice(q_start, min(q_start + block_q, num_q))
        offs_q = torch.arange(rows.start, rows.stop, device=q.device)
        q_tile = qc[:, rows].transpose(1, 2)
        running_max = qc.new_full(q_tile.shape[:3], -torch.inf)
        denominator = qc.new_zeros(q_tile.shape[:3])
        accumulator = torch.zeros_like(q_tile)
        for start, stop, diagonal in _key_ranges(num_q, num_k, capacity, q_start, block_q, block_k):
            keys = slice(start, stop)
            j0, thr, kpos, seen = _tile_keys(residue, key_pos, in_range, keys, q_start, diagonal, window_size)
            b0, b1 = _band_values(tc, keys, j0, seen)
            scores = torch.einsum("pgqd,pkd->pgqk", q_tile, kc[:, keys]) * scale
            logits, _after = _logits(scores, offs_q, thr, b0, b1, kpos, diagonal)
            new_max = torch.maximum(running_max, logits.amax(dim=3))
            safe_max = torch.where(new_max == -torch.inf, torch.zeros_like(new_max), new_max)
            weights = torch.exp(logits - safe_max.unsqueeze(-1))
            decay = torch.exp(running_max - safe_max)
            denominator = denominator * decay + weights.sum(dim=3)
            accumulator = accumulator * decay.unsqueeze(-1) + torch.einsum("pgqk,pkd->pgqd", weights, vc[:, keys])
            running_max = new_max
        seen_row = query_valid[:, rows].unsqueeze(1) & (denominator > 0)
        safe_denominator = torch.where(seen_row, denominator, torch.ones_like(denominator))
        out[:, :, rows] = torch.where(seen_row.unsqueeze(-1), accumulator / safe_denominator.unsqueeze(-1),
                                      torch.zeros_like(accumulator))
        lse[:, :, rows] = torch.where(seen_row, running_max + torch.log(safe_denominator),
                                      torch.full_like(running_max, -torch.inf))
    return out.transpose(1, 2).to(q.dtype), lse


def _row_base(lse, query_valid):
    """The backward's per-row log-sum-exp: +inf for a row that sees no key
    (invalid, or nothing visible), so its probabilities are exactly zero."""
    seen = query_valid.bool().unsqueeze(1) & (lse > -torch.inf)
    return torch.where(seen, lse, torch.full_like(lse, torch.inf))


def _reference_backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, lse, delta,
                        grad_out, window_size, scale, block_q, key_block_q, block_k, soft_table=None):
    """dQ, dK, dV of the attention under ``table`` and the gradient of
    ``soft_table`` (of ``table`` without it): the query-side pass (dQ, the
    soft attention's row statistics), then the key-side pass."""
    compute = torch.promote_types(q.dtype, torch.float32)
    num_pages, num_q, groups, head_dim = q.size()
    num_k, bands = k.size(1), table.size(2)
    qc, kc, vc, gc = q.to(compute), k.to(compute), v.to(compute), grad_out.to(compute)
    tc = table.to(compute)
    sc = tc if soft_table is None else soft_table.to(compute)
    in_range = _in_range(num_k, capacity, key_limit)
    base, delta = _row_base(lse.to(compute), query_valid), delta.to(compute)
    soft_base, soft_delta = (base, delta) if soft_table is None else (torch.empty_like(base), torch.empty_like(delta))
    grad_q = torch.zeros_like(qc)
    for q_start in range(0, num_q, block_q):
        rows = slice(q_start, min(q_start + block_q, num_q))
        offs_q = torch.arange(rows.start, rows.stop, device=q.device)
        q_tile, g_tile = qc[:, rows].transpose(1, 2), gc[:, rows].transpose(1, 2)
        row_base, row_delta = base[:, :, rows], delta[:, :, rows]
        dq = torch.zeros_like(q_tile)
        soft_max = qc.new_full(row_base.shape, -torch.inf)
        soft_sum, soft_dot = qc.new_zeros(row_base.shape), qc.new_zeros(row_base.shape)
        for start, stop, diagonal in _key_ranges(num_q, num_k, capacity, q_start, block_q, block_k):
            keys = slice(start, stop)
            j0, thr, kpos, seen = _tile_keys(residue, key_pos, in_range, keys, q_start, diagonal, window_size)
            scores = torch.einsum("pgqd,pkd->pgqk", q_tile, kc[:, keys]) * scale
            logits, _after = _logits(scores, offs_q, thr, *_band_values(tc, keys, j0, seen), kpos, diagonal)
            probs = torch.exp(logits - row_base.unsqueeze(-1))
            grad_probs = torch.einsum("pgqd,pkd->pgqk", g_tile, vc[:, keys])
            dq += torch.einsum("pgqk,pkd->pgqd", probs * (grad_probs - row_delta.unsqueeze(-1)), kc[:, keys])
            if soft_table is not None:
                soft, _after = _logits(scores, offs_q, thr, *_band_values(sc, keys, j0, seen), kpos, diagonal)
                new_max = torch.maximum(soft_max, soft.amax(dim=3))
                safe_max = torch.where(new_max == -torch.inf, torch.zeros_like(new_max), new_max)
                weights = torch.exp(soft - safe_max.unsqueeze(-1))
                decay = torch.exp(soft_max - safe_max)
                soft_sum = soft_sum * decay + weights.sum(dim=3)
                soft_dot = soft_dot * decay + (weights * grad_probs).sum(dim=3)
                soft_max = new_max
        grad_q[:, rows] = (dq * scale).transpose(1, 2)
        if soft_table is not None:
            seen_row = (row_base < torch.inf) & (soft_sum > 0)
            safe_sum = torch.where(seen_row, soft_sum, torch.ones_like(soft_sum))
            soft_base[:, :, rows] = torch.where(seen_row, soft_max + torch.log(safe_sum),
                                                torch.full_like(soft_sum, torch.inf))
            soft_delta[:, :, rows] = torch.where(seen_row, soft_dot / safe_sum, torch.zeros_like(soft_sum))

    grad_k, grad_v, grad_table = torch.zeros_like(kc), torch.zeros_like(vc), torch.zeros_like(sc)
    key_blocks = [(start, min(start + block_k, capacity), True) for start in range(0, capacity, block_k)]
    key_blocks += [(start, min(start + block_k, num_k), False) for start in range(capacity, num_k, block_k)]
    for start, stop, carried in key_blocks:
        keys = slice(start, stop)
        # a chunk block: the query blocks from the one holding its first key, the
        # causal test on those before the one holding its last key
        local = start - capacity
        q_begin = 0 if carried else (local // key_block_q) * key_block_q
        q_mid = 0 if carried else min(-(-(local + block_k - 1) // key_block_q) * key_block_q, num_q)
        band = (q_begin + residue[:, keys].long()) // window_size
        lower_sum = kc.new_zeros(band.shape)
        upper_sum = kc.new_zeros(band.shape)
        dk = kc.new_zeros((num_pages, stop - start, head_dim))
        dv = torch.zeros_like(dk)
        table_rows = grad_table[:, keys]
        for q_start in range(q_begin, num_q, key_block_q):
            rows = slice(q_start, min(q_start + key_block_q, num_q))
            offs_q = torch.arange(rows.start, rows.stop, device=q.device)
            q_tile, g_tile = qc[:, rows].transpose(1, 2), gc[:, rows].transpose(1, 2)
            diagonal = q_start < q_mid
            j0, thr, kpos, seen = _tile_keys(residue, key_pos, in_range, keys, q_start, diagonal, window_size)
            scores = torch.einsum("pgqd,pkd->pgqk", q_tile, kc[:, keys]) * scale
            logits, after = _logits(scores, offs_q, thr, *_band_values(tc, keys, j0, seen), kpos, diagonal)
            probs = torch.exp(logits - base[:, :, rows].unsqueeze(-1))
            dv += torch.einsum("pgqk,pgqd->pkd", probs, g_tile)
            grad_probs = torch.einsum("pgqd,pkd->pgqk", g_tile, vc[:, keys])
            grad_scores = probs * (grad_probs - delta[:, :, rows].unsqueeze(-1))
            dk += torch.einsum("pgqk,pgqd->pkd", grad_scores, q_tile)
            if soft_table is not None:
                soft, _after = _logits(scores, offs_q, thr, *_band_values(sc, keys, j0, seen), kpos, diagonal)
                soft_probs = torch.exp(soft - soft_base[:, :, rows].unsqueeze(-1))
                grad_scores = soft_probs * (grad_probs - soft_delta[:, :, rows].unsqueeze(-1))
            grad_bias = grad_scores.sum(dim=1)
            upper = torch.where(after, grad_bias, torch.zeros_like(grad_bias)).sum(dim=1)
            lower = torch.where(after, torch.zeros_like(grad_bias), grad_bias).sum(dim=1)
            # a key whose queries left its band stores the band (once: into zeros)
            moved = j0 > band
            table_rows.scatter_add_(2, band.unsqueeze(-1), (lower_sum * moved).unsqueeze(-1))
            lower_sum = torch.where(moved, upper_sum, lower_sum) + lower
            upper_sum = torch.where(moved, torch.zeros_like(upper_sum), upper_sum) + upper
            band = j0
        table_rows.scatter_add_(2, band.unsqueeze(-1), lower_sum.unsqueeze(-1))
        # beyond the last band thr is never reached: the upper sum is zero there
        inside = band + 1 < bands
        table_rows.scatter_add_(2, torch.clamp(band + 1, max=bands - 1).unsqueeze(-1),
                                (upper_sum * inside).unsqueeze(-1))
        grad_k[:, keys], grad_v[:, keys] = dk * scale, dv
    return grad_q.to(q.dtype), grad_k.to(k.dtype), grad_v.to(v.dtype), grad_table.to(table.dtype)


# =============================================================================
# Triton kernels
# =============================================================================

if HAS_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit
    def _key_meta(RES, KPOS, kbase, offs_k, k_mask):
        """The keys' residues and causal positions."""
        meta = kbase + offs_k
        return tl.load(RES + meta, mask=k_mask, other=0), tl.load(KPOS + meta, mask=k_mask, other=0)

    @triton.jit
    def _stored_rows(KROW, kbase, offs_k, k_mask, INDEXED: tl.constexpr):
        """Per key of a tile, the row of K and V that holds it: its row of the
        flat axis, or (INDEXED) the row KROW names for it."""
        if INDEXED:
            held = tl.load(KROW + kbase + offs_k, mask=k_mask, other=0)
        else:
            held = kbase + offs_k
        return held[:, None]

    @triton.jit
    def _key_tile(res, kpos, k_mask, q_start, W: tl.constexpr, DIAGONAL: tl.constexpr):
        """Per key, for the query block from q_start: whether its band j0 is
        one past q_start's (j0 = q_start // W + wrap), its band, threshold and
        whether the tile can see it."""
        wrap = (q_start % W + res) >= W
        j0 = q_start // W + wrap.to(tl.int32)
        thr = (j0 + 1) * W - res
        if DIAGONAL:
            seen = k_mask
        else:
            seen = k_mask & (kpos <= q_start)
        return wrap, j0, thr, seen

    @triton.jit
    def _band_pair(TABLE, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W: tl.constexpr, J: tl.constexpr):
        """A band-major table's values per key at bands j0 and j0 + 1 (clamped),
        in log2 units, -inf for a key the tile cannot see: rows jb, jb + 1 and
        jb + 2 (clamped) of jb = q_start // W, three coalesced loads that depend
        on no other load, then a select per key (wrap: j0 = jb + 1)."""
        jb = q_start // W
        row = TABLE + kbase + offs_k
        ta = tl.load(row + jb * NUM_K, mask=k_mask, other=0.0)
        tb = tl.load(row + tl.minimum(jb + 1, J - 1) * NUM_K, mask=k_mask, other=0.0)
        tc = tl.load(row + tl.minimum(jb + 2, J - 1) * NUM_K, mask=k_mask, other=0.0)
        t0 = tl.where(wrap, tb, ta)
        t1 = tl.where(wrap, tc, tb)
        return tl.where(seen, t0 * _LOG2E, float("-inf")), tl.where(seen, t1 * _LOG2E, float("-inf"))

    @triton.jit
    def _tl_logits(scores, offs_q, thr, b0, b1, kpos, DIAGONAL: tl.constexpr):
        """[rows, keys] scaled scores (log2 units) plus the band bias, -inf where
        a diagonal tile hides a key; and the side of thr each row falls on."""
        after = offs_q[:, None] >= thr[None, :]
        logits = scores + tl.where(after, b1[None, :], b0[None, :])
        if DIAGONAL:
            logits = tl.where(offs_q[:, None] >= kpos[None, :], logits, float("-inf"))
        return logits, after

    @triton.jit
    def _tl_logits_by_key(scores, offs_q, thr, b0, b1, kpos, DIAGONAL: tl.constexpr):
        """_tl_logits on key-major [keys, rows] scores."""
        after = offs_q[None, :] >= thr[:, None]
        logits = scores + tl.where(after, b1[:, None], b0[:, None])
        if DIAGONAL:
            logits = tl.where(offs_q[None, :] >= kpos[:, None], logits, float("-inf"))
        return logits, after

    @triton.jit
    def _load_rows(PTR, page, offs_q, head, offs_d, mask, s_p, s_c, s_g, s_d):
        return tl.load(PTR + page * s_p + offs_q[:, None] * s_c + head[:, None] * s_g + offs_d[None, :] * s_d,
                       mask=mask, other=0.0)

    @triton.jit
    def _query_blocks(LIMIT, QLIMIT, page, q_start, NUM_Q, BQ: tl.constexpr, BK: tl.constexpr):
        """The key ranges of the query block from q_start (carried slots below
        the key limit, the open and the diagonal chunk blocks); none for a
        block at or past the page's last valid query."""
        active = q_start < tl.load(QLIMIT + page)
        limit = tl.where(active, tl.load(LIMIT + page), 0)
        open_blocks = tl.where(active, (q_start + 1) // BK, 0)
        causal_blocks = tl.where(active, tl.cdiv(tl.minimum(q_start + BQ, NUM_Q), BK), 0)
        return limit, open_blocks, causal_blocks

    @triton.jit
    def _query_program(HEAVY_FIRST: tl.constexpr):
        """This program's (query block, page) of a (query blocks, pages) grid:
        the program ids, or HEAVY_FIRST the launch order (program id 0 the
        fastest) taken last query block first across the pages, so the blocks
        with the most chunk keys start first and the lightest end the launch.
        Every pair once; what a program computes does not change."""
        if HEAVY_FIRST:
            blocks = tl.num_programs(0)
            pages = tl.num_programs(1)
            order = tl.program_id(1) * blocks + tl.program_id(0)
            q_block = blocks - 1 - order // pages
            page = order % pages
        else:
            q_block = tl.program_id(0)
            page = tl.program_id(1)
        return q_block, page.to(tl.int64)

    @triton.jit
    def _fwd_block(q, offs_q, m_i, l_i, acc, K, V, KROW, TABLE, RES, KPOS, kbase, k_start, k_stop, q_start,
                   sk_n, sk_d, sv_n, sv_d, scale_log2, NUM_K,
                   W: tl.constexpr, J: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, BK: tl.constexpr,
                   DIAGONAL: tl.constexpr, INDEXED: tl.constexpr):
        offs_k = k_start + tl.arange(0, BK)
        offs_d = tl.arange(0, DP)
        k_mask = offs_k < k_stop
        kv_mask = k_mask[:, None] & (offs_d < D)[None, :]
        key_rows = _stored_rows(KROW, kbase, offs_k, k_mask, INDEXED)
        k = tl.load(K + key_rows * sk_n + offs_d[None, :] * sk_d, mask=kv_mask, other=0.0)
        v = tl.load(V + key_rows * sv_n + offs_d[None, :] * sv_d, mask=kv_mask, other=0.0)
        res, kpos = _key_meta(RES, KPOS, kbase, offs_k, k_mask)
        wrap, _j0, thr, seen = _key_tile(res, kpos, k_mask, q_start, W, DIAGONAL)
        b0, b1 = _band_pair(TABLE, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W, J)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_log2
        logits, _after = _tl_logits(scores, offs_q, thr, b0, b1, kpos, DIAGONAL)
        new_max = tl.maximum(m_i, tl.max(logits, 1))
        # a row with no visible key so far keeps max = -inf; subtracting a
        # finite stand-in keeps every exponent defined
        safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
        weights = tl.exp2(logits - safe_max[:, None])
        decay = tl.exp2(m_i - safe_max)
        new_acc = acc * decay[:, None] + tl.dot(weights.to(v.dtype), v, input_precision="ieee")
        return new_max, l_i * decay + tl.sum(weights, 1), new_acc

    @triton.jit
    def _tiled_fwd(
        Q, K, V, KROW, TABLE, RES, KPOS, QVALID, LIMIT, QLIMIT, CAPS, KBASE, CBASE, OUT, LSE,
        sq_p, sq_c, sq_g, sq_d,
        sk_n, sk_d,
        sv_n, sv_d,
        so_p, so_c, so_g, so_d,
        scale, NUM_Q, NUM_K, NUM_C,
        W: tl.constexpr, J: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        D: tl.constexpr, DP: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, INDEXED: tl.constexpr,
        LOOP_STAGES: tl.constexpr, HEAVY_FIRST: tl.constexpr,
    ):
        """One program per (query block, page): BQ queries x the page's G
        query heads (GP: G padded to a power of two). Keys on one flat axis of
        NUM_K rows: page p's CAPS[p] carried slots (visible below LIMIT[p])
        from row KBASE[p], its NUM_C chunk keys from row CBASE[p] + CAPS[p].
        TABLE is band-major [J, NUM_K]. INDEXED: K and V are stores, the key
        of flat row i at their row KROW[i] (int64). LOOP_STAGES as in
        _tiled_bwd_queries, HEAVY_FIRST as in _query_program: the schedule
        only, the same arithmetic in every program."""
        q_block, page = _query_program(HEAVY_FIRST)
        q_start = q_block * BQ
        rows = tl.arange(0, BQ * GP)
        offs_q = q_start + rows // GP
        head = rows % GP
        offs_d = tl.arange(0, DP)
        row_mask = (offs_q < NUM_Q) & (head < G)
        qd_mask = row_mask[:, None] & (offs_d < D)[None, :]
        q = _load_rows(Q, page, offs_q, head, offs_d, qd_mask, sq_p, sq_c, sq_g, sq_d)
        scale_log2 = scale * _LOG2E
        limit, open_blocks, causal_blocks = _query_blocks(LIMIT, QLIMIT, page, q_start, NUM_Q, BQ, BK)
        kbase = tl.load(KBASE + page)
        cbase = tl.load(CBASE + page)
        cap = tl.load(CAPS + page)
        m_i = tl.full([BQ * GP], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BQ * GP], dtype=tl.float32)
        acc = tl.zeros([BQ * GP, DP], dtype=tl.float32)
        for slot_block in tl.range(0, tl.cdiv(limit, BK), num_stages=LOOP_STAGES):
            m_i, l_i, acc = _fwd_block(q, offs_q, m_i, l_i, acc, K, V, KROW, TABLE, RES, KPOS, kbase, slot_block * BK, limit,
                                       q_start, sk_n, sk_d, sv_n, sv_d, scale_log2, NUM_K, W, J, D, DP, BK,
                                       False, INDEXED)
        for open_block in tl.range(0, open_blocks, num_stages=LOOP_STAGES):
            m_i, l_i, acc = _fwd_block(q, offs_q, m_i, l_i, acc, K, V, KROW, TABLE, RES, KPOS, cbase, cap + open_block * BK,
                                       cap + NUM_C, q_start, sk_n, sk_d, sv_n, sv_d, scale_log2, NUM_K, W, J, D, DP,
                                       BK, False, INDEXED)
        for diag_block in tl.range(open_blocks, causal_blocks, num_stages=LOOP_STAGES):
            m_i, l_i, acc = _fwd_block(q, offs_q, m_i, l_i, acc, K, V, KROW, TABLE, RES, KPOS, cbase, cap + diag_block * BK,
                                       cap + NUM_C, q_start, sk_n, sk_d, sv_n, sv_d, scale_log2, NUM_K, W, J, D, DP,
                                       BK, True, INDEXED)
        valid = tl.load(QVALID + page * NUM_Q + offs_q, mask=row_mask, other=0) != 0
        seen = valid & (l_i > 0)
        safe_l = tl.where(seen, l_i, 1.0)
        out = tl.where(seen[:, None], acc / safe_l[:, None], 0.0)
        tl.store(OUT + page * so_p + offs_q[:, None] * so_c + head[:, None] * so_g + offs_d[None, :] * so_d,
                 out.to(OUT.dtype.element_ty), mask=qd_mask)
        tl.store(LSE + (page * G + head) * NUM_Q + offs_q,
                 tl.where(seen, (m_i + tl.log2(safe_l)) / _LOG2E, float("-inf")), mask=row_mask)

    @triton.jit
    def _bwd_q_block(q, dout, offs_q, base, delta, dq, m2, l2, a2, K, V, KROW, TABLE, SOFT, RES, KPOS, kbase, k_start,
                     k_stop, q_start, sk_n, sk_d, sv_n, sv_d, scale_log2, NUM_K,
                     W: tl.constexpr, J: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, BK: tl.constexpr,
                     DIAGONAL: tl.constexpr, DUAL: tl.constexpr, INDEXED: tl.constexpr):
        offs_k = k_start + tl.arange(0, BK)
        offs_d = tl.arange(0, DP)
        k_mask = offs_k < k_stop
        kv_mask = k_mask[:, None] & (offs_d < D)[None, :]
        key_rows = _stored_rows(KROW, kbase, offs_k, k_mask, INDEXED)
        k = tl.load(K + key_rows * sk_n + offs_d[None, :] * sk_d, mask=kv_mask, other=0.0)
        v = tl.load(V + key_rows * sv_n + offs_d[None, :] * sv_d, mask=kv_mask, other=0.0)
        res, kpos = _key_meta(RES, KPOS, kbase, offs_k, k_mask)
        wrap, _j0, thr, seen = _key_tile(res, kpos, k_mask, q_start, W, DIAGONAL)
        b0, b1 = _band_pair(TABLE, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W, J)
        if DUAL:
            s0, s1 = _band_pair(SOFT, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W, J)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_log2
        logits, _after = _tl_logits(scores, offs_q, thr, b0, b1, kpos, DIAGONAL)
        # both tables' logits before the products: the scores and the per-key band
        # values are dead before dP and dQ (the same operations, in another order)
        if DUAL:
            soft, _soft_after = _tl_logits(scores, offs_q, thr, s0, s1, kpos, DIAGONAL)
            new_max = tl.maximum(m2, tl.max(soft, 1))
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            weights = tl.exp2(soft - safe_max[:, None])
            decay = tl.exp2(m2 - safe_max)
            new_l2 = l2 * decay + tl.sum(weights, 1)
        probs = tl.exp2(logits - base[:, None])
        dprobs = tl.dot(dout, tl.trans(v), input_precision="ieee")
        if DUAL:
            new_a2 = a2 * decay + tl.sum(weights * dprobs, 1)
        else:
            new_max, new_l2, new_a2 = m2, l2, a2
        dscores = probs * (dprobs - delta[:, None])
        new_dq = dq + tl.dot(dscores.to(k.dtype), k, input_precision="ieee")
        return new_dq, new_max, new_l2, new_a2

    @triton.jit
    def _tiled_bwd_queries(
        Q, K, V, KROW, TABLE, SOFT, RES, KPOS, LIMIT, QLIMIT, CAPS, KBASE, CBASE, BASE, DELTA, DOUT, DQ, SBASE, SDELTA,
        sq_p, sq_c, sq_g, sq_d,
        sk_n, sk_d,
        sv_n, sv_d,
        scale, NUM_Q, NUM_K, NUM_C,
        W: tl.constexpr, J: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        D: tl.constexpr, DP: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, DUAL: tl.constexpr,
        INDEXED: tl.constexpr, LOOP_STAGES: tl.constexpr, HEAVY_FIRST: tl.constexpr,
    ):
        """One program per (query block, page; HEAVY_FIRST as in _query_program,
        the schedule only): dQ of TABLE's attention. DUAL:
        SOFT's attention's per-row log-sum-exp (log2 units, +inf for a row that
        sees nothing) into SBASE and its delta into SDELTA. BASE is TABLE's
        log-sum-exp in log2 units, +inf likewise; DOUT and DQ are contiguous
        [P, NUM_Q, G, D]; BASE, DELTA, SBASE, SDELTA [P, G, NUM_Q]; TABLE and
        SOFT band-major [J, NUM_K]. LOOP_STAGES: the key loops' pipeline depth
        named on the loops, which pipelines every load of a step (the keys'
        residues, positions and band values too, not only the products'
        operands); None leaves the loops to the launch's default."""
        q_block, page = _query_program(HEAVY_FIRST)
        q_start = q_block * BQ
        rows = tl.arange(0, BQ * GP)
        offs_q = q_start + rows // GP
        head = rows % GP
        offs_d = tl.arange(0, DP)
        row_mask = (offs_q < NUM_Q) & (head < G)
        qd_mask = row_mask[:, None] & (offs_d < D)[None, :]
        q = _load_rows(Q, page, offs_q, head, offs_d, qd_mask, sq_p, sq_c, sq_g, sq_d)
        dout = _load_rows(DOUT, page, offs_q, head, offs_d, qd_mask, NUM_Q * G * D, G * D, D, 1)
        stat = (page * G + head) * NUM_Q + offs_q
        base = tl.load(BASE + stat, mask=row_mask, other=float("inf"))
        delta = tl.load(DELTA + stat, mask=row_mask, other=0.0)
        scale_log2 = scale * _LOG2E
        limit, open_blocks, causal_blocks = _query_blocks(LIMIT, QLIMIT, page, q_start, NUM_Q, BQ, BK)
        kbase = tl.load(KBASE + page)
        cbase = tl.load(CBASE + page)
        cap = tl.load(CAPS + page)
        dq = tl.zeros([BQ * GP, DP], dtype=tl.float32)
        m2 = tl.full([BQ * GP], float("-inf"), dtype=tl.float32)
        l2 = tl.zeros([BQ * GP], dtype=tl.float32)
        a2 = tl.zeros([BQ * GP], dtype=tl.float32)
        for slot_block in tl.range(0, tl.cdiv(limit, BK), num_stages=LOOP_STAGES):
            dq, m2, l2, a2 = _bwd_q_block(q, dout, offs_q, base, delta, dq, m2, l2, a2, K, V, KROW, TABLE, SOFT, RES, KPOS,
                                          kbase, slot_block * BK, limit, q_start, sk_n, sk_d, sv_n, sv_d,
                                          scale_log2, NUM_K, W, J, D, DP, BK, False, DUAL, INDEXED)
        for open_block in tl.range(0, open_blocks, num_stages=LOOP_STAGES):
            dq, m2, l2, a2 = _bwd_q_block(q, dout, offs_q, base, delta, dq, m2, l2, a2, K, V, KROW, TABLE, SOFT, RES, KPOS,
                                          cbase, cap + open_block * BK, cap + NUM_C, q_start, sk_n, sk_d, sv_n,
                                          sv_d, scale_log2, NUM_K, W, J, D, DP, BK, False, DUAL, INDEXED)
        for diag_block in tl.range(open_blocks, causal_blocks, num_stages=LOOP_STAGES):
            dq, m2, l2, a2 = _bwd_q_block(q, dout, offs_q, base, delta, dq, m2, l2, a2, K, V, KROW, TABLE, SOFT, RES, KPOS,
                                          cbase, cap + diag_block * BK, cap + NUM_C, q_start, sk_n, sk_d, sv_n,
                                          sv_d, scale_log2, NUM_K, W, J, D, DP, BK, True, DUAL, INDEXED)
        grad_row = ((page * NUM_Q + offs_q[:, None]) * G + head[:, None]) * D + offs_d[None, :]
        tl.store(DQ + grad_row, (dq * scale).to(DQ.dtype.element_ty), mask=qd_mask)
        if DUAL:
            seen = (base < float("inf")) & (l2 > 0)
            safe_l2 = tl.where(seen, l2, 1.0)
            tl.store(SBASE + stat, tl.where(seen, m2 + tl.log2(safe_l2), float("inf")), mask=row_mask)
            tl.store(SDELTA + stat, tl.where(seen, a2 / safe_l2, 0.0), mask=row_mask)

    @triton.jit
    def _bwd_k_block(k, v, offs_k, k_mask, res, kpos, dk, dv, band, lower_sum, upper_sum, Q, DOUT, BASE, DELTA, SBASE,
                     SDELTA, TABLE, SOFT, DTABLE, page, kbase, q_start, sq_p, sq_c, sq_g, sq_d, scale_log2, NUM_Q,
                     NUM_K,
                     W: tl.constexpr, J: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                     DP: tl.constexpr, BQ: tl.constexpr, DIAGONAL: tl.constexpr, DUAL: tl.constexpr):
        """One query step of the key-side pass on key-major [keys, rows]
        tiles: dV += P^T dO, dK += dS^T Q, and the band sums per key reduced
        along the rows."""
        rows = tl.arange(0, BQ * GP)
        offs_q = q_start + rows // GP
        head = rows % GP
        offs_d = tl.arange(0, DP)
        row_mask = (offs_q < NUM_Q) & (head < G)
        qd_mask = row_mask[:, None] & (offs_d < D)[None, :]
        q = _load_rows(Q, page, offs_q, head, offs_d, qd_mask, sq_p, sq_c, sq_g, sq_d)
        dout = _load_rows(DOUT, page, offs_q, head, offs_d, qd_mask, NUM_Q * G * D, G * D, D, 1)
        stat = (page * G + head) * NUM_Q + offs_q
        base = tl.load(BASE + stat, mask=row_mask, other=float("inf"))
        delta = tl.load(DELTA + stat, mask=row_mask, other=0.0)
        wrap, j0, thr, seen = _key_tile(res, kpos, k_mask, q_start, W, DIAGONAL)
        b0, b1 = _band_pair(TABLE, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W, J)
        if DUAL:
            soft_base = tl.load(SBASE + stat, mask=row_mask, other=float("inf"))
            soft_delta = tl.load(SDELTA + stat, mask=row_mask, other=0.0)
            s0, s1 = _band_pair(SOFT, kbase, offs_k, k_mask, q_start, wrap, seen, NUM_K, W, J)
        scores = tl.dot(k, tl.trans(q), input_precision="ieee") * scale_log2
        logits, after = _tl_logits_by_key(scores, offs_q, thr, b0, b1, kpos, DIAGONAL)
        # both tables' probabilities before the products, the band sums before dK: the
        # scores are dead before dV, the score gradients of the table before dK (the
        # same operations, in another order)
        if DUAL:
            soft, _soft_after = _tl_logits_by_key(scores, offs_q, thr, s0, s1, kpos, DIAGONAL)
            soft_probs = tl.exp2(soft - soft_base[None, :])
        probs = tl.exp2(logits - base[None, :])
        new_dv = dv + tl.dot(probs.to(dout.dtype), dout, input_precision="ieee")
        dprobs = tl.dot(v, tl.trans(dout), input_precision="ieee")
        dscores = probs * (dprobs - delta[None, :])
        if DUAL:
            dbias = soft_probs * (dprobs - soft_delta[None, :])
        else:
            dbias = dscores
        upper = tl.sum(tl.where(after, dbias, 0.0), 1)
        lower = tl.sum(tl.where(after, 0.0, dbias), 1)
        new_dk = dk + tl.dot(dscores.to(q.dtype), q, input_precision="ieee")
        # a key whose queries left its band stores the band (once: into zeros)
        moved = j0 > band
        tl.store(DTABLE + band * NUM_K + kbase + offs_k, lower_sum, mask=k_mask & moved)
        new_lower = tl.where(moved, upper_sum, lower_sum) + lower
        new_upper = tl.where(moved, 0.0, upper_sum) + upper
        return new_dk, new_dv, j0, new_lower, new_upper

    @triton.jit
    def _tiled_bwd_keys(
        Q, K, V, KROW, TABLE, SOFT, RES, KPOS, LIMIT, QLIMIT, CAPS, KBASE, CBASE, BASE, DELTA, SBASE, SDELTA, DOUT, DK, DV,
        DTABLE,
        sq_p, sq_c, sq_g, sq_d,
        sk_n, sk_d,
        sv_n, sv_d,
        scale, NUM_Q, NUM_K, NUM_C, CARRIED_BLOCKS,
        W: tl.constexpr, J: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        D: tl.constexpr, DP: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, DUAL: tl.constexpr,
        INDEXED: tl.constexpr, LOOP_STAGES: tl.constexpr,
    ):
        """One program per (key block, page): dK, dV of TABLE's attention and
        the table gradient (SOFT's with DUAL, from SBASE and SDELTA) of the keys
        it owns, over every query block below the page's query limit that sees
        them. DK, DV are contiguous [NUM_K, D] (the flat axis, also when
        INDEXED); TABLE, SOFT and DTABLE are band-major [J, NUM_K], DTABLE
        starting at zero. LOOP_STAGES as in _tiled_bwd_queries (the rows'
        statistics and the keys' band values pipelined with Q and dO)."""
        index = tl.program_id(0)
        page = tl.program_id(1).to(tl.int64)
        limit = tl.load(LIMIT + page)
        cap = tl.load(CAPS + page)
        q_limit = tl.load(QLIMIT + page)
        is_carried = index < CARRIED_BLOCKS
        kbase = tl.where(is_carried, tl.load(KBASE + page), tl.load(CBASE + page))
        local_start = (index - CARRIED_BLOCKS) * BK
        k_start = tl.where(is_carried, index * BK, cap + local_start)
        k_stop = tl.where(is_carried, limit, cap + NUM_C)
        offs_k = k_start + tl.arange(0, BK)
        offs_d = tl.arange(0, DP)
        k_mask = offs_k < k_stop
        kv_mask = k_mask[:, None] & (offs_d < D)[None, :]
        key_rows = _stored_rows(KROW, kbase, offs_k, k_mask, INDEXED)
        k = tl.load(K + key_rows * sk_n + offs_d[None, :] * sk_d, mask=kv_mask, other=0.0)
        v = tl.load(V + key_rows * sv_n + offs_d[None, :] * sv_d, mask=kv_mask, other=0.0)
        res, kpos = _key_meta(RES, KPOS, kbase, offs_k, k_mask)
        scale_log2 = scale * _LOG2E
        # a chunk block: the query blocks from the one holding its first key, the
        # causal test on those before the one holding its last key; carried
        # blocks: every query block, none at or beyond the key limit; no query
        # block at or past the query limit (rows past the page's last valid
        # query see nothing)
        q_begin = tl.where(is_carried, 0, (local_start // BQ) * BQ)
        q_end = tl.where(is_carried & (k_start >= limit), 0, q_limit)
        q_mid = tl.where(is_carried, 0, tl.minimum(tl.cdiv(local_start + BK - 1, BQ) * BQ, q_end))
        dk = tl.zeros([BK, DP], dtype=tl.float32)
        dv = tl.zeros([BK, DP], dtype=tl.float32)
        band = (q_begin + res) // W
        lower_sum = tl.zeros([BK], dtype=tl.float32)
        upper_sum = tl.zeros([BK], dtype=tl.float32)
        for diag_start in tl.range(q_begin, q_mid, BQ, num_stages=LOOP_STAGES):
            dk, dv, band, lower_sum, upper_sum = _bwd_k_block(
                k, v, offs_k, k_mask, res, kpos, dk, dv, band, lower_sum, upper_sum, Q, DOUT, BASE, DELTA, SBASE,
                SDELTA, TABLE, SOFT, DTABLE, page, kbase, diag_start, sq_p, sq_c, sq_g, sq_d, scale_log2, NUM_Q, NUM_K,
                W, J, G, GP, D, DP, BQ, True, DUAL,
            )
        for open_start in tl.range(q_mid, q_end, BQ, num_stages=LOOP_STAGES):
            dk, dv, band, lower_sum, upper_sum = _bwd_k_block(
                k, v, offs_k, k_mask, res, kpos, dk, dv, band, lower_sum, upper_sum, Q, DOUT, BASE, DELTA, SBASE,
                SDELTA, TABLE, SOFT, DTABLE, page, kbase, open_start, sq_p, sq_c, sq_g, sq_d, scale_log2, NUM_Q, NUM_K,
                W, J, G, GP, D, DP, BQ, False, DUAL,
            )
        last = band * NUM_K + kbase + offs_k
        tl.store(DTABLE + last, lower_sum, mask=k_mask)
        # beyond the last band thr is never reached: the upper sum is zero there
        tl.store(DTABLE + last + NUM_K, upper_sum, mask=k_mask & (band + 1 < J))
        # the skipped carried keys (at or beyond limit) get their zeros too
        owned = offs_k < tl.where(is_carried, cap, cap + NUM_C)
        out_row = (kbase + offs_k)[:, None] * D + offs_d[None, :]
        out_mask = owned[:, None] & (offs_d < D)[None, :]
        tl.store(DK + out_row, (dk * scale).to(DK.dtype.element_ty), mask=out_mask)
        tl.store(DV + out_row, dv.to(DV.dtype.element_ty), mask=out_mask)


def _triton_blocks(window_size, block_q, groups, block_k, head_dim):
    """(queries per tile, padded query heads, padded head dim)."""
    block_q = _power_of_two_at_most(min(block_q, window_size))
    group_pad = triton.next_power_of_2(groups)
    assert block_q * group_pad >= MIN_TRITON_BLOCK and block_k >= MIN_TRITON_BLOCK, (
        f"the Triton backend needs tiles of at least {MIN_TRITON_BLOCK} rows and keys: window {window_size}, "
        f"{block_q} queries x {group_pad} heads, block_k {block_k}"
    )
    assert block_k == _power_of_two_at_most(block_k), block_k
    return block_q, group_pad, max(MIN_TRITON_BLOCK, triton.next_power_of_2(head_dim))


def _query_limit(query_valid):
    """[P] int32: one past each page's last valid query (0 for a page with
    none); the kernels skip the query blocks at or past it."""
    num_q = query_valid.size(1)
    index = torch.arange(1, num_q + 1, dtype=torch.int32, device=query_valid.device)
    return (query_valid.to(torch.int32) * index).amax(dim=1).to(torch.int32)


def _band_major(table):
    """[..., J] -> contiguous [J, keys], the kernels' table layout (the keys on
    one flat axis)."""
    return table.reshape(-1, table.size(-1)).t().contiguous()


def _key_layout(k, key_limit, capacity, num_q):
    """The kernels' flat key axis: (each page's first carried row [P] int64,
    its first chunk row minus its carried slots [P] int64, its carried slots
    [P] int32, the chunk keys per page). ``k``: the keys on that axis (their
    values are not read)."""
    if k.ndim == 2:
        return *_page_bases(key_limit, k.size(0), num_q), key_limit, num_q
    num_k = k.size(1)
    pages = torch.arange(k.size(0), device=k.device) * num_k
    return pages, pages, torch.full_like(key_limit, capacity), num_k - capacity


def _triton_forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, scale, blocks,
                    stores=None):
    """table: band-major [J, keys]. ``stores``: (keys, values, rows), read in
    place of k and v (tiled_bias_attention)."""
    num_pages, num_q, groups, head_dim = q.size()
    block_q, _key_block_q, block_k = blocks
    block_q, group_pad, padded_dim = _triton_blocks(window_size, block_q, groups, block_k, head_dim)
    out = torch.empty((num_pages, num_q, groups, head_dim), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_pages, groups, num_q), dtype=torch.float32, device=q.device)
    bases, chunk_bases, caps, num_chunk = _key_layout(k, key_limit, capacity, num_q)
    k, v, key_rows = (k.view(-1, head_dim), v.view(-1, head_dim), bases) if stores is None else stores
    assert table.numel() < 2**31, table.size()
    _key_q, _key_k, stages, pipelined = _launch(q.dtype)
    with torch.cuda.device(q.device):
        _tiled_fwd[(triton.cdiv(num_q, block_q), num_pages)](
            q, k, v, key_rows, table, residue, key_pos, query_valid, key_limit, _query_limit(query_valid), caps, bases,
            chunk_bases, out, lse,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            scale, num_q, table.size(1), num_chunk,
            W=window_size, J=table.size(0), G=groups, GP=group_pad, D=head_dim, DP=padded_dim,
            BQ=block_q, BK=block_k, INDEXED=stores is not None,
            LOOP_STAGES=stages[0] if pipelined[0] else None, HEAVY_FIRST=HEAVY_FIRST,
            num_warps=WARPS[0], num_stages=stages[0],
        )
    return out, lse


def _launch(dtype) -> tuple:
    """(key-side queries per step or None for the caller's, key-side keys per program, stages,
    pipelined loads) of a launch on inputs of ``dtype``."""
    if dtype == torch.float32:
        return FP32_KEY_BLOCK_Q, FP32_KEY_BLOCK_K, FP32_STAGES, (False, False, False)
    return None, KEY_BLOCK_K, STAGES, PIPELINE_LOADS


def _triton_backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, base, delta, grad_out,
                     window_size, scale, blocks, soft_table=None, stores=None):
    """base: the per-row log-sum-exp in log2 units (_row_base); table and
    soft_table band-major [J, keys]; the table gradient returned (band-
    major) is soft_table's when given. ``stores``: (keys, values, rows), read
    in place of k and v; the key and value gradients stay k's and v's shape."""
    num_pages, num_q, groups, head_dim = q.size()
    bases, chunk_bases, caps, num_chunk = _key_layout(k, key_limit, capacity, num_q)
    key_shape, key_dtype = k.size(), k.dtype
    k, v, key_rows = (k.view(-1, head_dim), v.view(-1, head_dim), bases) if stores is None else stores
    num_k, bands = table.size(1), table.size(0)
    assert table.numel() < 2**31, table.size()
    block_q, key_block_q, block_k = blocks
    fixed_key_q, key_block_k, stages, pipelined = _launch(q.dtype)
    key_block_q = fixed_key_q or key_block_q
    block_q, group_pad, padded_dim = _triton_blocks(window_size, block_q, groups, block_k, head_dim)
    key_block_q, _group_pad, _padded_dim = _triton_blocks(window_size, key_block_q, groups, key_block_k, head_dim)
    grad_out = grad_out.to(q.dtype).contiguous()
    grad_q = torch.empty(q.size(), dtype=q.dtype, device=q.device)
    grad_k = torch.empty((num_k, head_dim), dtype=key_dtype, device=k.device)
    grad_v = torch.empty((num_k, head_dim), dtype=key_dtype, device=v.device)
    grad_table = torch.zeros(table.size(), dtype=table.dtype, device=table.device)
    dual = soft_table is not None
    soft_base, soft_delta = (torch.empty_like(base), torch.empty_like(delta)) if dual else (base, delta)
    soft = soft_table if dual else table
    query_limit = _query_limit(query_valid)
    carried_blocks = triton.cdiv(capacity, key_block_k)
    shapes = dict(W=window_size, J=bands, G=groups, GP=group_pad, D=head_dim, DP=padded_dim, BK=block_k, DUAL=dual,
                  INDEXED=stores is not None)
    strides = (*q.stride(), *k.stride(), *v.stride())
    with torch.cuda.device(q.device):
        _tiled_bwd_queries[(triton.cdiv(num_q, block_q), num_pages)](
            q, k, v, key_rows, table, soft, residue, key_pos, key_limit, query_limit, caps, bases, chunk_bases, base,
            delta, grad_out, grad_q, soft_base, soft_delta, *strides, scale, num_q, num_k, num_chunk,
            BQ=block_q, **shapes, LOOP_STAGES=stages[1] if pipelined[1] else None, HEAVY_FIRST=HEAVY_FIRST,
            num_warps=WARPS[1], num_stages=stages[1],
        )
        _tiled_bwd_keys[(carried_blocks + triton.cdiv(num_chunk, key_block_k), num_pages)](
            q, k, v, key_rows, table, soft, residue, key_pos, key_limit, query_limit, caps, bases, chunk_bases, base,
            delta, soft_base, soft_delta, grad_out, grad_k, grad_v, grad_table,
            *strides, scale, num_q, num_k, num_chunk, carried_blocks,
            BQ=key_block_q, **{**shapes, "BK": key_block_k}, LOOP_STAGES=stages[2] if pipelined[2] else None,
            num_warps=WARPS[2], num_stages=stages[2],
        )
    return grad_q, grad_k.view(key_shape), grad_v.view(key_shape), grad_table


# =============================================================================
# Autograd
# =============================================================================


def _forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, scale, blocks,
             use_triton, stores=None):
    if use_triton:
        return _triton_forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size,
                               scale, blocks, stores)
    block_q, _key_block_q, block_k = blocks
    if stores is not None:
        k, v = stores[0][stores[2]], stores[1][stores[2]]
    if k.ndim == 2:
        (k, v, residue, key_pos, table), _held, _rows = _rectangle(
            (k, v, residue, key_pos, table), key_limit, capacity, q.size(1))
    return _reference_forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size,
                              scale, block_q, block_k)


def _backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, lse, delta, grad_out,
              window_size, scale, blocks, use_triton, soft_table=None, stores=None):
    if use_triton:
        base = _row_base(lse, query_valid) * LOG2E
        *grads, grad_table = _triton_backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity,
                                              base.contiguous(), delta.float().contiguous(), grad_out, window_size,
                                              scale, blocks, soft_table, stores)
        return *grads, grad_table.t().reshape(*k.shape[:-1], -1)
    held = None
    if stores is not None:
        k, v = stores[0][stores[2]], stores[1][stores[2]]
    if k.ndim == 2:
        tables = (table,) if soft_table is None else (table, soft_table)
        (k, v, residue, key_pos, table, *soft), held, rows = _rectangle(
            (k, v, residue, key_pos, *tables), key_limit, capacity, q.size(1))
        soft_table = soft[0] if soft else None
    grad_q, *grads = _reference_backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, lse,
                                         delta, grad_out, window_size, scale, *blocks, soft_table=soft_table)
    if held is not None:  # back on the flat axis: every row is one held slot's
        grads = [grad.new_empty((int(held.sum()), grad.size(-1))).index_copy_(0, rows[held], grad[held])
                 for grad in grads]
    return grad_q, *grads


def _delta(out, grad_out, lse):
    """rowsum(out * dO) as [P, G, num_q]."""
    return (out.to(lse.dtype) * grad_out.to(lse.dtype)).sum(dim=-1).transpose(1, 2)


# None, or a dict the attention calls add their hard-dead tile counts to (count_dead_tiles):
# scripts/train_step_profile.py sets it for one step of a real group
TILE_CENSUS = None


def count_dead_tiles(census, prefix, table, residue, key_pos, query_valid, key_limit, capacity, window_size,
                     block_q, block_k, batch=32):
    """Adds to ``census`` (int64 tensors, keys "<prefix> tiles", "<prefix> dead tiles", "<prefix>
    carried key reads", "<prefix> carried dead key reads") the (query block, key block) tiles
    the Triton kernels visit with ``block_q`` queries and ``block_k`` keys per tile, and those
    in which every key is dead for every query of the block: hard-masked (the table at both
    bands j0 and j0 + 1 the block's queries read is the evaluation rule's mask) or seen by none
    of the block's queries. A dead tile adds exact zeros to every forward row (a skip would be
    bit for bit) and no dQ, dK or dV; the soft table's gradient still reads it. The carried key
    reads count each carried key once per query block that visits it. Arguments as the
    kernels take them: table [P, num_k, J] or the flat [T, J], hard values."""
    from atom.attention import MASK_VALUE

    num_q = query_valid.size(1)
    if table.ndim == 2:  # the flat axis as rectangles (a slot without a key: never seen)
        (table, residue, _same, key_pos), _held, _rows = _rectangle((table, residue, residue, key_pos), key_limit,
                                                                    capacity, num_q)
    pages, num_k, bands = table.shape
    block_q = _power_of_two_at_most(min(block_q, window_size))
    dead = table <= MASK_VALUE / 2
    in_range = _in_range(num_k, capacity, key_limit)
    q_limit = _query_limit(query_valid.bool()).long()
    carried_tiles = -(-key_limit.long() // block_k)
    residue, key_pos = residue.long(), key_pos.long()

    def blocks_of(flags, keys):  # [P, S, keys] -> [P, S, ceil(keys / block_k)]: every key dead
        if keys == 0:
            return flags.new_zeros((*flags.shape[:2], 0))
        pad = -keys % block_k
        flags = torch.nn.functional.pad(flags, (0, pad), value=True)
        return flags.view(*flags.shape[:2], -1, block_k).all(dim=-1)

    counts = dict.fromkeys(("tiles", "dead tiles", "carried key reads", "carried dead key reads"), 0)
    for first in range(0, num_q, block_q * batch):
        starts = torch.arange(first, min(first + block_q * batch, num_q), block_q, device=table.device)
        stops = torch.clamp(starts + block_q, max=num_q)
        j0 = torch.clamp((starts.view(1, -1, 1) + residue.unsqueeze(1)) // window_size, max=bands - 1)
        both = dead.unsqueeze(1).expand(-1, starts.numel(), -1, -1)
        hard = both.gather(3, j0.unsqueeze(-1)).squeeze(-1) & both.gather(
            3, torch.clamp(j0 + 1, max=bands - 1).unsqueeze(-1)).squeeze(-1)
        unseen = (key_pos.unsqueeze(1) >= stops.view(1, -1, 1)) | ~in_range.unsqueeze(1)
        inert = hard | unseen
        active = (starts.view(1, -1) < q_limit.view(-1, 1)).unsqueeze(-1)  # [P, S, 1]
        carried = blocks_of(inert[..., :capacity], capacity)
        chunk = blocks_of(inert[..., capacity:], num_k - capacity)
        visits_carried = active & (torch.arange(carried.size(-1), device=table.device) < carried_tiles.view(-1, 1, 1))
        visits_chunk = active & (torch.arange(chunk.size(-1), device=table.device).view(1, 1, -1) * block_k
                                 < stops.view(1, -1, 1))
        counts["tiles"] += visits_carried.sum() + visits_chunk.sum()
        counts["dead tiles"] += (visits_carried & carried).sum() + (visits_chunk & chunk).sum()
        reads = active & in_range[:, :capacity].unsqueeze(1)
        counts["carried key reads"] += reads.sum()
        counts["carried dead key reads"] += (reads & hard[..., :capacity]).sum()
    for name, value in counts.items():
        key = f"{prefix} {name}"
        census[key] = census.get(key, 0) + value


def _census(table, residue, key_pos, query_valid, key_limit, capacity, window_size, blocks, key_side):
    """TILE_CENSUS's counts for one call: the forward's and the query-side backward's tiles, and
    with ``key_side`` (a call with a backward) the key-side backward's."""
    block_q, key_block_q, block_k = blocks
    with torch.no_grad():
        count_dead_tiles(TILE_CENSUS, "forward", table, residue, key_pos, query_valid, key_limit, capacity,
                         window_size, block_q, block_k)
        if key_side:
            count_dead_tiles(TILE_CENSUS, "key side", table, residue, key_pos, query_valid, key_limit, capacity,
                             window_size, key_block_q, KEY_BLOCK_K)


class _TiledBiasAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, table, residue, key_pos, query_valid, key_limit, key_store, value_store, key_rows,
                capacity, window_size, scale, blocks, use_triton):
        if TILE_CENSUS is not None:
            _census(table, residue, key_pos, query_valid, key_limit, capacity, window_size, blocks, False)
        stores = None if key_rows is None else (key_store, value_store, key_rows)
        if use_triton:
            q, table = q.contiguous(), _band_major(table)
            if stores is None:
                k, v = k.contiguous(), v.contiguous()
        out, lse = _forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, scale,
                            blocks, use_triton, stores)
        ctx.save_for_backward(q, k, v, table, residue, key_pos, query_valid, key_limit, out, lse, *(stores or ()))
        ctx.settings = (capacity, window_size, scale, blocks, use_triton)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        q, k, v, table, residue, key_pos, query_valid, key_limit, out, lse, *stores = ctx.saved_tensors
        capacity, window_size, scale, blocks, use_triton = ctx.settings
        # d score = prob * (d prob - delta); an lse gradient adds prob * d lse
        delta = _delta(out, grad_out, lse) - grad_lse
        grads = _backward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, lse, delta, grad_out,
                          window_size, scale, blocks, use_triton, stores=stores or None)
        return (*grads, *([None] * 12))


class _TiledStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, table, soft_table, residue, key_pos, query_valid, key_limit, key_store, value_store,
                key_rows, capacity, window_size, scale, blocks, use_triton):
        if TILE_CENSUS is not None:
            _census(table, residue, key_pos, query_valid, key_limit, capacity, window_size, blocks, True)
        stores = None if key_rows is None else (key_store, value_store, key_rows)
        if use_triton:
            q, table, soft_table = q.contiguous(), _band_major(table), _band_major(soft_table)
            if stores is None:
                k, v = k.contiguous(), v.contiguous()
        out, lse = _forward(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, scale,
                            blocks, use_triton, stores)
        ctx.save_for_backward(q, k, v, table, soft_table, residue, key_pos, query_valid, key_limit, out, lse,
                              *(stores or ()))
        ctx.settings = (capacity, window_size, scale, blocks, use_triton)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, table, soft_table, residue, key_pos, query_valid, key_limit, out, lse, *stores = ctx.saved_tensors
        capacity, window_size, scale, blocks, use_triton = ctx.settings
        grad_q, grad_k, grad_v, grad_soft = _backward(
            q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, lse, _delta(out, grad_out, lse),
            grad_out, window_size, scale, blocks, use_triton, soft_table=soft_table, stores=stores or None,
        )
        return grad_q, grad_k, grad_v, None, grad_soft, *([None] * 12)


def _tiled_settings(q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size,
                    block_q, block_k, backend, stores=None):
    """The shared argument checks; returns (query_valid, (block_q,
    key_block_q, block_k), use_triton, the stores' three tensors or Nones)."""
    if stores is not None:
        key_store, value_store, key_rows = stores
        assert k.ndim == 2 and key_rows.size() == k.shape[:1] and key_rows.dtype == torch.int64, (
            k.size(), key_rows.size(), key_rows.dtype)
        assert key_store.ndim == 2 and key_store.size() == value_store.size(), (key_store.size(), value_store.size())
        assert key_store.dtype == value_store.dtype == k.dtype and key_store.size(1) == k.size(1), key_store.size()
        assert key_store.is_contiguous() and value_store.is_contiguous() and key_rows.is_contiguous()
        assert not key_store.requires_grad and not value_store.requires_grad, "the stores' gradients are k's and v's"
        torch._assert_async(((key_rows >= 0) & (key_rows < key_store.size(0))).all(), "a key's row is in its store")
    num_pages, num_q, _groups, head_dim = q.size()
    keys = k.shape[:-1]
    assert k.size() == v.size() and k.size(-1) == head_dim, (k.size(), v.size())
    if k.ndim == 2:
        torch._assert_async(
            (key_limit.sum() + num_pages * num_q == k.size(0)) & (key_limit <= capacity).all(),
            "a flat key axis holds each page's carried keys below its limit and num_q chunk keys",
        )
    else:
        assert k.ndim == 3 and k.size(0) == num_pages and 0 <= capacity <= k.size(1), (k.size(), capacity)
    assert table.shape[:-1] == keys, table.size()
    assert table.size(-1) > (num_q + window_size - 2) // window_size, (
        table.size(), num_q, window_size,
    )
    assert q.dtype == k.dtype == v.dtype, (q.dtype, k.dtype, v.dtype)
    assert residue.size() == key_pos.size() == keys
    assert residue.dtype == key_pos.dtype == key_limit.dtype == torch.int32
    assert query_valid.size() == (num_pages, num_q) and query_valid.dtype == torch.bool
    assert key_limit.size() == (num_pages,)
    if backend is None:
        backend = "triton" if HAS_TRITON and q.is_cuda else "reference"
    assert backend in ("triton", "reference"), backend
    if backend == "triton":
        assert HAS_TRITON and q.is_cuda, "the Triton backend needs CUDA tensors"
        assert table.dtype == torch.float32, table.dtype
        query_valid = query_valid.to(torch.int8)
    # a query block must not span more than one band boundary per key
    queries = (BLOCK_Q, KEY_BLOCK_Q) if block_q is None else (block_q, block_q)
    blocks = (int(min(queries[0], window_size)), int(min(queries[1], window_size)),
              int(BLOCK_K if block_k is None else block_k))
    return query_valid, blocks, backend == "triton", stores or (None, None, None)


def tiled_straight_through_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    soft_table: torch.Tensor,
    residue: torch.Tensor,
    key_pos: torch.Tensor,
    query_valid: torch.Tensor,
    key_limit: torch.Tensor,
    capacity: int,
    window_size: int,
    scale: float,
    block_q: int | None = None,
    block_k: int | None = None,
    backend: str | None = None,
    stores: tuple | None = None,
) -> torch.Tensor:
    """The attention under ``table`` (the value, differentiable in q, k and
    v; ``table`` gets no gradient) plus the zero-valued term A(soft_table) -
    sg(A(soft_table)) over constant q, k and v (``soft_table``'s gradient):
    the module docstring's straight-through pair, arguments as in
    tiled_bias_attention, ``soft_table`` shaped like ``table``. Returns out
    [P, num_q, G, D]."""
    assert soft_table.size() == table.size() and soft_table.dtype == table.dtype, (soft_table.size(), table.size())
    query_valid, blocks, use_triton, stores = _tiled_settings(
        q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, block_q, block_k, backend,
        stores,
    )
    return _TiledStraightThrough.apply(
        q, k, v, table.detach(), soft_table, residue.contiguous(), key_pos.contiguous(),
        query_valid.contiguous(), key_limit.contiguous(), *stores, int(capacity),
        int(window_size), float(scale), blocks, use_triton,
    )


def tiled_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    residue: torch.Tensor,
    key_pos: torch.Tensor,
    query_valid: torch.Tensor,
    key_limit: torch.Tensor,
    capacity: int,
    window_size: int,
    scale: float,
    block_q: int | None = None,
    block_k: int | None = None,
    backend: str | None = None,
    stores: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped-query attention with the banded per-key bias of the module
    docstring.

    q: [P, num_q, G, D]; k, v: [P, num_k, D] laid out concat(carried, chunk)
    with ``capacity`` carried keys; table: [P, num_k, J] (differentiable),
    J > (num_q + W - 2) // W; residue, key_pos: [P, num_k] int32 (key_pos:
    -1 or >= num_q for a carried key, k or >= num_q for chunk key k);
    query_valid: [P, num_q] bool; key_limit: [P] int32, the carried keys at or
    beyond it are invisible (their key_pos says so too).
    block_q, block_k: tile sizes (default: the module's BLOCK_Q / KEY_BLOCK_Q
    queries and BLOCK_K keys; block_q is capped at W). backend: "triton" |
    "reference" (default: triton on CUDA when available).

    Returns (out [P, num_q, G, D], lse [P, G, num_q] in fp32, or in the
    promoted input dtype on the reference backend); differentiable in q, k,
    v and table.

    The flat layout (k, v: [T, D]; table: [T, J]; residue, key_pos: [T]):
    every page's keys on one axis, first each page's key_limit[p] carried
    keys (all below its limit), the pages in order, then each page's num_q
    chunk keys, so no page is padded to the largest; ``capacity`` then only
    bounds key_limit.

    ``stores`` (the flat layout only): (keys [N, D], values [N, D], rows [T]
    int64), contiguous and without gradient. The key and the value of flat
    row i are then rows[i] of the stores, read where they are (no [T, D]
    copy is made); k and v give the flat axis its shape and take the key and
    value gradients, and their values are never read (a zero expanded to
    [T, D] holds no memory).
    """
    query_valid, blocks, use_triton, stores = _tiled_settings(
        q, k, v, table, residue, key_pos, query_valid, key_limit, capacity, window_size, block_q, block_k, backend,
        stores,
    )
    return _TiledBiasAttention.apply(
        q, k, v, table, residue.contiguous(), key_pos.contiguous(),
        query_valid.contiguous(), key_limit.contiguous(), *stores, int(capacity),
        int(window_size), float(scale), blocks, use_triton,
    )
