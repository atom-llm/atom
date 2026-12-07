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

"""Paged cache layer with multi-window eviction at inference time.

Per retained token (per KV head) the cache stores, next to the KV blocks:
original sequence position, cumulative log-retention R, and — for the
boundary scorer only — the token's rank-r pre-RoPE key feature. The qk
scorers' key feature is the post-RoPE key itself, so they store nothing
extra: scoring gathers the deciding tokens' keys straight from the paged
KV blocks. Scoring runs at production time: the boundary feature of step
q immediately scores every token whose age is a multiple of
`window_size` (the new token scores itself), and the resulting delta is
enforced at that token's next crossing, q + window_size — so no boundary
feature is ever stored. Eviction is monotone (R only
decreases), so evicted slots are compacted by moving tokens from the logical
tail. Rows of a batch may sit at different sequence positions
(variable-length prompts).
"""

import math
import os

import torch

from atom.cache_paged import AtomPagedCacheLayer
from atom.memory_stats import MultiWindowMemoryStats

LOG_HALF = math.log(0.5)


def gate_only_log_retention(
    keep_logit: torch.Tensor,  # float32-castable, any shape: minus the one-shot close logit
    tau: float,
    noise: torch.Tensor | None = None,  # the key's draw, same shape
) -> torch.Tensor:
    """dms_multi_window_gate_only: a key's one retention decision, decided at its
    first crossing and held at every later one. A tie keeps the key, as the one-shot
    rule does, wherever logsigmoid(0) rounds against log 1/2."""
    keep_logit = keep_logit.float()
    if noise is not None:
        keep_logit = keep_logit + noise.float()
    return torch.nn.functional.logsigmoid(torch.where(keep_logit == 0.0, 1e-6, keep_logit) / tau)


@torch.compile()
def _decode_step(
    positions: torch.Tensor,  # [page_batch] int32, sequence position per row
    new_k: torch.Tensor,  # [page_batch, head_dim]
    new_v: torch.Tensor,
    new_blr: torch.Tensor | None,
    orig_pos: torch.Tensor,
    log_retention: torch.Tensor,
    key_bias: torch.Tensor | None,  # [page_batch, cap] float32 key-side keep logits
    new_key_bias: torch.Tensor | None,  # [page_batch] the new token's
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    block_table: torch.Tensor,
    cache_seq_lengths: torch.Tensor,
    window: int,
    block_size: int,
    k_top: int,
    score_scale: float,
    initial_alpha_bias: float,
    tau: float,
    gate_only: bool = False,
):
    """One decode step: enforce due crossings, compact, append, then score
    this step's boundary against the tokens whose next crossing it decides
    (``gate_only``: the new token only, new_key_bias its whole keep logit).

    Score-at-production: a crossing enforced at step q was already scored at
    step q - window, so accumulators are enforcement-ready as stored and no
    boundary feature needs to be kept. Fixed shapes and no data-dependent
    branches, so the whole step compiles to a single graph with no host
    synchronization. Rows may sit at different sequence positions
    (variable-length batches).
    """
    page_batch, cap = orig_pos.shape
    lengths = cache_seq_lengths.clone()
    device = orig_pos.device

    row1 = torch.arange(page_batch, device=device)
    idx = torch.arange(cap, device=device, dtype=torch.int32)
    valid = idx[None, :] < lengths[:, None]
    age = positions[:, None] - orig_pos
    due = valid & (age >= window) & (age % window == 0)

    evict = due & (log_retention < LOG_HALF)
    num_evicted = evict.sum(dim=1).to(lengths.dtype)
    new_lengths = lengths - num_evicted

    # compaction: fill holes below new_lengths with survivors from the tail.
    # Hole i (i-th evicted slot below new_lengths, ascending) is filled by
    # mover i (i-th surviving slot at/above new_lengths, ascending); the counts
    # always match and are bounded by k_top. Ranks come from one stacked
    # cumsum scattered into a fixed-size pair list, avoiding topk/sort kernels.
    below = idx[None, :] < new_lengths[:, None]
    is_hole = evict & below
    is_mover = valid & ~evict & ~below
    part = torch.stack([is_hole, is_mover], dim=1)  # [page_batch, 2, cap]
    # dtype=int32 is load-bearing: cumsum PROMOTES to int64 regardless of input
    # dtype, so the old `.to(torch.int32)` bought nothing and the scan produced
    # an int64 [page_batch, 2, cap] intermediate.
    ranks = torch.cumsum(part.to(torch.int32), dim=-1, dtype=torch.int32)
    # ranks is a cumsum of 0/1, hence non-decreasing, so the j-th set slot
    # (1-indexed) is the first position where ranks >= j — exactly a
    # searchsorted. That replaces a cap-wide scatter in which ~cap-k_top of
    # every row's lanes wrote to one dummy column (a same-address write storm)
    # with page_batch*2*k_top binary searches. Truncation at k_top is preserved
    # because only j = 1..k_top are looked up.
    # kept strictly 3-D: an earlier form used reshape + expand +
    # repeat_interleave to flatten to [page_batch*2, cap], which lowered fine
    # on the CPU inductor backend but raised
    # "InductorError: NotImplementedError: View" on CUDA (run 26924), where
    # extern kernels are stricter about view inputs. searchsorted accepts N-D
    # sorted input with matching leading dims, so no flattening is needed.
    want = torch.arange(1, k_top + 1, device=device, dtype=torch.int32)
    found = torch.searchsorted(
        ranks.contiguous(),
        want[None, None, :].expand(page_batch, 2, k_top).contiguous(),
    )
    # padded lanes self-copy a slot that is never a real destination:
    # slot new_length (abandoned tail) for rows that evicted, slot 0 otherwise
    safe = torch.where(
        num_evicted > 0, new_lengths, torch.zeros_like(new_lengths)
    ).to(torch.long)
    lane_ok = want[None, None, :] <= ranks[:, :, -1:]  # j-th slot exists here
    pairs = torch.where(
        lane_ok, found, safe[:, None, None].expand(page_batch, 2, k_top)
    )
    dst = pairs[:, 0]
    src = pairs[:, 1]
    row = row1[:, None]

    orig_pos[row, dst] = orig_pos[row, src]
    log_retention[row, dst] = log_retention[row, src]
    if key_bias is not None:
        key_bias[row, dst] = key_bias[row, src]
    src_block = block_table[row, src // block_size].to(torch.long)
    dst_block = block_table[row, dst // block_size].to(torch.long)
    key_blocks[dst_block, dst % block_size] = key_blocks[src_block, src % block_size]
    value_blocks[dst_block, dst % block_size] = value_blocks[
        src_block, src % block_size
    ]

    # append the new token at new_lengths
    pos = new_lengths.to(torch.long)
    block_id = block_table[row1, pos // block_size].to(torch.long)
    offset = pos % block_size
    # NO TRAILING INTEGER SELECT. Written as [block_id, offset, 0, :] this
    # append costs a full copy of the entire page pool, twice per tensor, per
    # layer, per token: the trailing `0` makes functionalization emit
    # select -> index_put -> select_scatter, and inductor's reinplacing pass
    # does not fire across the view, so it materializes key_blocks whole and
    # reads-modifies-writes all of it to place 32x128 values. Two index
    # tensors and no select reinplaces to index_put_ on the base, exactly as
    # the compaction write above already does.
    key_blocks[block_id, offset] = new_k[:, None, :]
    value_blocks[block_id, offset] = new_v[:, None, :]
    orig_pos[row1, pos] = positions
    log_retention[row1, pos] = 0.0
    if key_bias is not None:
        key_bias[row1, pos] = new_key_bias.float()

    cache_seq_lengths.copy_(new_lengths + 1)

    if gate_only:
        log_retention[row1, pos] = gate_only_log_retention(new_key_bias, tau)
        return

    # this step's boundary decides the crossings landing window steps from
    # now: score every surviving token whose age is a multiple of window
    # (the new token scores itself); enforcement reads these accumulators
    deciding = (idx[None, :] < cache_seq_lengths[:, None]) & (
        (positions[:, None] - orig_pos) % window == 0
    )
    # per-slot additive keep logits: the key-side term stored at production
    extra = key_bias
    # the key features are the stored keys. Extract the
    # deciding slots (at most k_top) with the same cumsum-rank scatter as
    # the compaction pairs and gather their keys from the paged blocks.
    # same searchsorted rewrite as the compaction pairs above; padded lanes
    # take slot 0 here, matching the old zeros-initialised scatter target
    drank = torch.cumsum(deciding.to(torch.int32), dim=-1, dtype=torch.int32)
    dec_valid = idx[None, :k_top] < drank[:, -1:]
    dec_idx = torch.where(
        dec_valid,
        torch.searchsorted(
            drank.contiguous(),
            want[None, :].expand(page_batch, k_top).contiguous(),
        ),
        torch.zeros((), dtype=torch.long, device=device),
    )
    dec_block = block_table[row1[:, None], dec_idx // block_size].to(torch.long)
    dec_keys = key_blocks[dec_block, dec_idx % block_size, 0]
    scores = (dec_keys.float() * new_blr[:, None, :].float()).sum(
        -1
    ) * score_scale + initial_alpha_bias
    if extra is not None:
        scores = scores + extra.gather(1, dec_idx)
    delta = torch.where(
        dec_valid, torch.nn.functional.logsigmoid(scores / tau), 0.0
    )
    log_retention.scatter_add_(1, dec_idx, delta)


class AtomMultiWindowCacheLayer(AtomPagedCacheLayer):
    """Paged KV cache with per-crossing multi-window eviction."""

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        multi_window_rank: int,
        multi_window_score_scale: float,
        multi_window_initial_alpha_bias: float,
        tau: float,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        multi_window_key_gate: bool = False,
        multi_window_gate_only: bool = False,
    ):
        super().__init__(
            dms_window_size=dms_window_size,
            max_context_length=max_context_length,
            block_size=block_size,
            growth_factor=growth_factor,
            accommodate_min_initial_context_length=accommodate_min_initial_context_length,
            disable_eviction=True,  # bypass single-window recent_info machinery
            pool_prealloc_worst_case=False,  # multi-window evicts: pool grows with kept size
        )
        self.rank = multi_window_rank
        self.score_scale = float(multi_window_score_scale)
        self.initial_alpha_bias = float(multi_window_initial_alpha_bias)
        self.tau = float(tau)

        self.orig_pos = None  # [page_batch, cap] int32
        self.log_retention = None  # [page_batch, cap] float32
        # dms_multi_window_gate_only: a key's one decision is its accumulator from
        # production on, so its keep logit is not stored
        self.gate_only = bool(multi_window_gate_only)
        self.use_key_bias = bool(multi_window_key_gate) and not self.gate_only
        self.key_bias = None  # [page_batch, cap] float32 key-side keep logits
        self.next_pos = 0  # host-side upper bound over all rows' positions
        self._pos_tensor = None  # [page_batch] int32, per-row sequence position
        self._max_len_ub = 0
        self._capacity_slots = None  # [page_batch] slots provisioned at last resync
        self._graph_frozen = False
        # diagnostic memory-event counters (atom/memory_stats.py); off by
        # default, eager decode only, never touch cache state
        self.memory_stats_enabled = False
        self.memory_stats = None

        # bucketed watermark: per-step kernels, the SDPA gather bound, and
        # (when graph-frozen) physical page preallocation run over
        # [:, :_active_cap] instead of the full metadata capacity, so the
        # per-token cost tracks the COMPRESSED length rather than the decode
        # horizon. Eager buckets are powers of two (recompiles of the
        # compiled step stay O(log length)); frozen buckets add
        # watermark_margin slots of guaranteed-sound replay headroom.
        self.watermark_margin = 1024
        self._active_cap = None  # current slice extent (None until first use)
        self._graph_pos_horizon = None  # frozen: position bound (total_tokens)
        self._graph_safe_steps = None  # frozen: remaining sound steps (None = unbounded)

        # AtomCache.get_cr / mode-API compatibility
        self.paged_cache = self
        self._mode = "start"

    def enable_memory_stats(self):
        self.memory_stats_enabled = True

    def _memory_stats_for(self, page_batch: int, heads: int, device) -> MultiWindowMemoryStats:
        if self.memory_stats is None:
            self.memory_stats = MultiWindowMemoryStats(
                page_batch=page_batch,
                window=self.dms_window_size,
                max_context_length=self.max_context_length,
                device=device,
            )
        self.memory_stats.heads = heads
        return self.memory_stats

    def record_prefill_memory_stats(
        self, death_local: torch.Tensor, lengths: torch.Tensor, heads: int
    ):
        """Called by the prefill attention path with row-local death positions
        ([page_batch, L]) and true row lengths ([page_batch])."""
        if not self.memory_stats_enabled:
            return
        assert self.next_pos == 0, "prefill memory stats need an empty cache"
        stats = self._memory_stats_for(death_local.size(0), heads, death_local.device)
        stats.record_prefill(death_local, lengths)

    # ------------------------------------------------------------------
    # Mode API (called by AtomCache._match_single_layer_mode)
    # ------------------------------------------------------------------

    def prefill_mode(self):
        self._mode = "prefill"

    def inference_mode(self):
        self._mode = "inference"

    def start_mode(self):
        assert self.next_pos == 0, "cache is not empty in start mode"
        self._mode = "start"

    def is_prefill_mode(self):
        return self._mode == "prefill"

    def is_inference_mode(self):
        return self._mode == "inference"

    # ------------------------------------------------------------------
    # Storage management
    # ------------------------------------------------------------------

    def reset(self):
        super().reset()
        self.orig_pos = None
        self.log_retention = None
        self.next_pos = 0
        self._pos_tensor = None
        self._max_len_ub = 0
        self._capacity_slots = None
        self._graph_frozen = False
        self.memory_stats = None
        self._active_cap = None
        self._graph_pos_horizon = None
        self._graph_safe_steps = None
        self._mode = "start"

    def _eager_bucket(self, needed: int) -> int:
        """Power-of-two slice extent covering `needed` slots (floored at the
        preallocation minimum): the compiled decode step re-specializes only
        when the extent changes, so growth costs O(log length) recompiles."""
        return max(self.min_initial_context_length, 1 << max(0, (needed - 1).bit_length()))

    def _refresh_eager_cap(self, needed: int):
        """Grow the eager slice extent to cover `needed`; shrink only past a
        full power-of-two level so oscillation never thrashes recompiles."""
        target = self._eager_bucket(needed)
        if (
            self._active_cap is None
            or target > self._active_cap
            or target * 2 <= self._active_cap
        ):
            self._active_cap = target

    def offload(self):
        super().offload()
        if self.orig_pos is not None:
            self.orig_pos = self.orig_pos.to("cpu", non_blocking=True)
            self.log_retention = self.log_retention.to("cpu", non_blocking=True)
            if self.key_bias is not None:
                self.key_bias = self.key_bias.to("cpu", non_blocking=True)
        if self._pos_tensor is not None:
            self._pos_tensor = self._pos_tensor.to("cpu", non_blocking=True)

    def prefetch(self):
        super().prefetch()
        if self.orig_pos is not None and self.orig_pos.device != self.device:
            self.orig_pos = self.orig_pos.to(self.device, non_blocking=True)
            self.log_retention = self.log_retention.to(self.device, non_blocking=True)
            if self.key_bias is not None:
                self.key_bias = self.key_bias.to(self.device, non_blocking=True)
        if self._pos_tensor is not None and self._pos_tensor.device != self.device:
            self._pos_tensor = self._pos_tensor.to(self.device, non_blocking=True)

    def _init_metadata(self, cap: int, dtype: torch.dtype):
        self.orig_pos = torch.zeros(
            (self.page_batch, cap), dtype=torch.int32, device=self.device
        )
        self.log_retention = torch.zeros(
            (self.page_batch, cap), dtype=torch.float32, device=self.device
        )
        self.key_bias = (
            torch.zeros((self.page_batch, cap), dtype=torch.float32, device=self.device)
            if self.use_key_bias
            else None
        )

    @property
    def true_lengths(self) -> torch.Tensor | None:
        """Per-row count of processed tokens (compression-ratio denominator)."""
        return self._pos_tensor

    def _ensure_metadata_capacity(self, needed: int):
        cap = self.orig_pos.size(1)
        if needed <= cap:
            return
        new_cap = max(needed, int(math.ceil(cap * self.growth_factor)))
        new_cap = min(new_cap, max(self.max_context_length, needed))

        def grow(t: torch.Tensor):
            pad_shape = (t.size(0), new_cap - t.size(1)) + t.shape[2:]
            return torch.cat(
                [t, torch.zeros(pad_shape, dtype=t.dtype, device=t.device)], dim=1
            )

        self.orig_pos = grow(self.orig_pos)
        self.log_retention = grow(self.log_retention)
        if self.key_bias is not None:
            self.key_bias = grow(self.key_bias)

    def metadata_bytes(self) -> int:
        """Bytes used by eviction metadata (for memory accounting)."""
        total = 0
        for t in (self.orig_pos, self.log_retention, self.key_bias):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    # ------------------------------------------------------------------
    # CUDA-graph decode support
    # ------------------------------------------------------------------

    def freeze_for_graph_decode(self, total_tokens: int):
        """Preallocate metadata and block columns for a bucketed watermark just
        above the current compressed length and disable per-step host
        maintenance, so decode_update issues no host synchronization,
        allocation, or tensor reallocation (safe to capture in a CUDA graph and
        replay). `total_tokens` bounds POSITIONS only; capacity tracks the
        kept size, so per-step kernels, the SDPA gather, and physical pages
        stay compressed-sized. A row grows at most one slot per step, so the
        freeze is sound for graph_replay_budget() further steps — the runner
        must re-freeze (and re-capture) when that budget is exhausted. When
        the bucket reaches the horizon the budget is unbounded (the horizon
        itself caps every length)."""
        assert total_tokens <= self.max_context_length, (
            f"graph decode horizon {total_tokens} exceeds max_context_length "
            f"{self.max_context_length}"
        )
        assert total_tokens >= self.next_pos, (
            f"graph decode horizon {total_tokens} below current position "
            f"{self.next_pos}"
        )
        assert self.key_blocks is not None, (
            "freeze_for_graph_decode requires an initialized cache"
        )
        if self.orig_pos is None:
            self._init_metadata(
                cap=self.min_initial_context_length, dtype=self.key_blocks.dtype
            )
        # host sync: true per-row lengths -> watermark (frees surplus pages)
        if self.cache_seq_lengths is not None:
            self._resync_block_columns()
        margin = self.watermark_margin
        # per-row capacities round UP to block_size: only a margin that
        # block_size divides keeps every row's capacity <= its bucket <=
        # page_cap. A non-dividing margin lets capacity exceed page_cap, so
        # the budget would authorize appends past _active_cap - a silent
        # out-of-bounds metadata write under graph replay.
        assert margin % self.block_size == 0, (
            f"watermark_margin {margin} must be a multiple of block_size "
            f"{self.block_size}"
        )
        bucket = -(-(self._max_len_ub + 1 + margin) // margin) * margin
        # pages and the replay budget track the bucket; slice widths keep the
        # min_initial_context_length floor (widths are cheap and eager/frozen
        # stay bit-comparable, pages are the memory). Provisioning pages by
        # the floored width would pin dense-sized physical memory whenever the
        # preallocation hint equals the horizon.
        page_cap = min(total_tokens, bucket)
        active_cap = max(page_cap, min(total_tokens, self.min_initial_context_length))
        self._ensure_metadata_capacity(active_cap)
        per_row = page_cap < total_tokens and self.cache_seq_lengths is not None
        if not per_row:
            # the horizon itself caps every row (or no row lengths exist
            # yet): uniform fill, unbounded budget - exact old behavior
            needed_cols = (page_cap - 1) // self.block_size + 1
            self._fill_block_columns(needed_cols)
            self._capacity_slots = torch.full(
                (self.page_batch,),
                needed_cols * self.block_size,
                dtype=torch.int64,
                device=self.device,
            )
            self._graph_safe_steps = (
                None if page_cap >= total_tokens else page_cap - self._max_len_ub - 1
            )
        else:
            # each page row gets its OWN length + margin of columns. The
            # uniform fill sized every row for the heaviest (row, head), and
            # per-head kept lengths are heavily skewed, so it pinned a
            # max-row-sized pool per row; per-row provisioning keeps physical
            # pages at kept size. The budget is the smallest per-row slack,
            # so no replayed step can outgrow any row's columns; slack >=
            # watermark_margin by construction, so the re-freeze cadence is
            # unchanged.
            lengths = self.cache_seq_lengths.to(torch.int64)
            target_cols = (lengths + margin) // self.block_size + 1
            idx = torch.arange(self.block_table.size(1), device=self.device)
            missing = (idx[None, :] < target_cols[:, None]) & (self.block_table == -1)
            count = int(missing.sum())
            if count > 0:
                self.block_table[missing] = self._get_free_pages(count)
            self._capacity_slots = target_cols * self.block_size
            self._graph_safe_steps = int((self._capacity_slots - lengths - 1).min())
        if os.environ.get("ATOM_POOL_TRACE") and self.cache_seq_lengths is not None:
            # pool high-water attribution: the uniform fill provisions every
            # page row to the bucket of the MAXIMUM (row, head) kept length,
            # so uniform_pages - per_row_pages is the price of sizing all
            # rows for the heaviest one; per_row_pages is what per-row
            # provisioning (the resync rule) would allocate instead
            lengths = self.cache_seq_lengths.to(torch.int64)
            needed_cols = (page_cap - 1) // self.block_size + 1
            per_row_pages = int(
                ((torch.clamp(lengths, min=1) - 1) // self.block_size + 2).sum()
            )
            print(
                f"POOLTRACE freeze pb={self.page_batch}"
                f" len_min={int(lengths.min())}"
                f" len_med={int(lengths.median())}"
                f" len_max={int(lengths.max())}"
                f" bucket={bucket} page_cap={page_cap}"
                f" uniform_pages={self.page_batch * needed_cols}"
                f" per_row_pages={per_row_pages}"
                f" alloc_pages={int((self.block_table != -1).sum())}"
                f" free_pages={int(self.free_page_ids.numel())}"
                f" pool_blocks={int(self.key_blocks.size(0))}",
                flush=True,
            )
        self._active_cap = active_cap
        self._max_len_ub = page_cap
        self._graph_pos_horizon = total_tokens
        self._graph_frozen = True

    def graph_replay_budget(self) -> int | None:
        """Remaining decode steps the current freeze is guaranteed sound for
        (None = unbounded). The bench re-freezes and re-captures at zero."""
        return self._graph_safe_steps if self._graph_frozen else None

    def unfreeze_for_eager_decode(self):
        """Return to eager per-step maintenance — the capture-failure fallback
        and the end-of-decode tail. The frozen fill provisions exactly the
        bucket with no per-row spare column, while eager appends assume the
        spare the periodic resync maintains — a row near the bucket boundary
        would append into an unprovisioned column before the next periodic
        resync runs. Resync here (host sync is fine on this path) so eager
        growth, resyncs, and the SDPA bound resume from a valid invariant,
        and no finite budget is left behind to exhaust with nobody
        re-freezing."""
        self._graph_frozen = False
        self._graph_pos_horizon = None
        self._graph_safe_steps = None
        if self.cache_seq_lengths is not None:
            self._resync_block_columns()

    def graph_replay_advance(self, steps: int):
        """Advance host-side counters after `steps` replays of a captured
        decode step: replay updates all tensor state, but the python-side
        bookkeeping in decode_update does not run. (Capture is the mirror
        image — bookkeeping runs without tensor effects — so the caller
        snapshots and restores the counters around it.) Each step also
        consumes one slot of the frozen watermark's replay budget."""
        self.next_pos += steps
        self.cumulative_length += steps
        if self._graph_safe_steps is not None:
            self._graph_safe_steps -= steps

    def graph_host_state(self):
        """Host-side bookkeeping mutated by a decode forward; snapshot around
        CUDA-graph capture and restore afterwards."""
        return (self.next_pos, self.cumulative_length, self._graph_safe_steps)

    def restore_graph_host_state(self, state):
        self.next_pos, self.cumulative_length, self._graph_safe_steps = state

    def decode_length_bound(self) -> int:
        """Host-side upper bound on any row's cache length, sync-free; used
        by the SDPA paged-attention fallback to size its gather. Never below
        the preallocation floor, so eager and graph-frozen decode gather the
        same width and stay bit-comparable (see the AtomPagedCacheLayer
        docstring). The watermark caps it, so the gather is compressed-sized
        instead of position-sized."""
        if self._graph_frozen:
            bound = self._max_len_ub
        else:
            bound = self.next_pos
            if self._active_cap is not None:
                bound = min(bound, self._active_cap)
        return max(bound, self.min_initial_context_length)

    # ------------------------------------------------------------------
    # Prefill handoff
    # ------------------------------------------------------------------

    def prefill_pack(
        self,
        key_states: torch.Tensor,  # [batch, heads, S, head_dim], left padded
        value_states: torch.Tensor,
        log_retention: torch.Tensor,  # [batch, heads, S]
        orig_pos: torch.Tensor,  # [batch, heads, S]
        sequence_lengths: torch.Tensor,  # [batch, heads]
        true_lengths: torch.Tensor,  # [batch, heads] tokens processed per row
        key_bias: torch.Tensor | None = None,  # [batch, heads, S] key-side keep logits
    ):
        """Write prefill survivors into an empty cache.

        `log_retention` must already carry each token's pending delta from its
        latest in-prompt decision boundary (score-at-production), as returned
        by compute_multi_window_inference_state.
        """
        assert self.next_pos == 0, "prefill_pack requires an empty cache"
        batch, heads, seq, _head_dim = key_states.size()

        self.fast_update_ignore_eviction(
            key_states=key_states,
            value_states=value_states,
            sequence_lengths=sequence_lengths,
        )

        if self.orig_pos is None:
            self._init_metadata(
                cap=max(seq, self.min_initial_context_length), dtype=key_states.dtype
            )
        self._ensure_metadata_capacity(seq)

        page_batch = batch * heads
        lengths = sequence_lengths.reshape(page_batch)
        retention = log_retention.reshape(page_batch, seq)
        positions = orig_pos.reshape(page_batch, seq)

        # left padded source -> positions [0, s) per row
        idx = torch.arange(seq, device=self.device, dtype=torch.int32)
        src = torch.clamp((seq - lengths)[:, None] + idx[None, :], max=seq - 1).to(torch.long)
        valid = idx[None, :] < lengths[:, None]

        self.orig_pos[:, :seq][valid] = positions.gather(1, src)[valid].to(torch.int32)
        self.log_retention[:, :seq][valid] = retention.gather(1, src)[valid].float()
        if self.key_bias is not None:
            assert key_bias is not None, "the key gate needs the prefill's key-side logits"
            self.key_bias[:, :seq][valid] = key_bias.reshape(page_batch, seq).gather(1, src)[valid].float()

        self._pos_tensor = true_lengths.reshape(page_batch).to(torch.int32).to(self.device)
        self.next_pos = int(true_lengths.max())
        assert self.next_pos <= self.max_context_length, (
            f"prompt length {self.next_pos} exceeds max_context_length "
            f"{self.max_context_length}"
        )
        self.cumulative_length = self.next_pos
        self._resync_block_columns()
        self._shrink_metadata_to_watermark()

    def _shrink_metadata_to_watermark(self):
        # the prompt-sized metadata buffers were only needed to receive the
        # prefill scatter; survivors live below the compressed watermark, so
        # truncating them here is what makes the steady-state metadata
        # footprint (and every subsequent per-step kernel) compressed-sized
        self._refresh_eager_cap(self._max_len_ub + self.block_size + 1)
        if self._active_cap < self.orig_pos.size(1):
            self.orig_pos = self.orig_pos[:, : self._active_cap].contiguous()
            self.log_retention = self.log_retention[:, : self._active_cap].contiguous()
            if self.key_bias is not None:
                self.key_bias = self.key_bias[:, : self._active_cap].contiguous()

    def prefill_extend(
        self,
        carried_keys: torch.Tensor,  # [page_batch, M, head_dim], slot order
        carried_values: torch.Tensor,
        carried_keep: torch.Tensor,  # [page_batch, M] bool, survives the chunk
        carried_log_retention: torch.Tensor,  # [page_batch, M] after the chunk
        key_states: torch.Tensor,  # the chunk's survivors, as in prefill_pack
        value_states: torch.Tensor,
        log_retention: torch.Tensor,
        orig_pos: torch.Tensor,
        sequence_lengths: torch.Tensor,
        added_lengths: torch.Tensor,  # [batch, heads] tokens the chunk processed per row
        key_bias: torch.Tensor | None = None,  # [batch, heads, S] the survivors' key-side keep logits
    ):
        """A later chunk of a chunked prefill: drop the tokens in memory that
        died inside the chunk, then append the chunk's survivors.

        The carried K/V are the caller's gathered copy of this cache (it
        attended over them), so survivors are written back in slot order
        without aliasing; with the chunk's survivors behind them the memory
        stays position-ordered, exactly as a single-shot prefill_pack lays it
        out. Pages past the compacted lengths are freed before the append, so
        the pool tracks the retained set between chunks.
        """
        assert self.next_pos > 0, "prefill_extend continues a prefill; use prefill_pack first"
        assert not self._graph_frozen, "resumed prefill on a frozen cache"
        batch, heads, seq, _head_dim = key_states.size()
        page_batch = batch * heads
        assert page_batch == self.page_batch
        width = carried_keep.size(1)

        rows, slots = carried_keep.nonzero(as_tuple=True)
        dst = (carried_keep.cumsum(dim=1) - 1)[rows, slots]
        block = self.block_table[rows, dst // self.block_size].to(torch.long)
        self.key_blocks[block, dst % self.block_size, 0] = carried_keys[rows, slots]
        self.value_blocks[block, dst % self.block_size, 0] = carried_values[rows, slots]
        self.orig_pos[rows, dst] = self.orig_pos[rows, slots]
        self.log_retention[rows, dst] = carried_log_retention[rows, slots].float()
        if self.key_bias is not None:
            self.key_bias[rows, dst] = self.key_bias[rows, slots]
        base = carried_keep.sum(dim=1)
        self.cache_seq_lengths.copy_(base)

        # the bulk append expects exactly the columns up to length // block_size
        idx = torch.arange(self.block_table.size(1), device=self.device)
        surplus = (self.block_table != -1) & (
            idx[None, :] > (base // self.block_size)[:, None]
        )
        pages = self.block_table[surplus]
        if pages.numel() > 0:
            self.free_page_ids = torch.cat([self.free_page_ids, pages.to(torch.int32)])
            self.block_table[surplus] = -1

        self.fast_update_ignore_eviction(
            key_states=key_states,
            value_states=value_states,
            sequence_lengths=sequence_lengths,
        )

        self._ensure_metadata_capacity(width + seq)
        lengths = sequence_lengths.reshape(page_batch)
        idx = torch.arange(seq, device=self.device, dtype=torch.int64)
        src = torch.clamp((seq - lengths)[:, None] + idx[None, :], max=seq - 1).to(torch.long)
        rows, cols = (idx[None, :] < lengths[:, None]).nonzero(as_tuple=True)
        dst = base[rows] + cols
        self.orig_pos[rows, dst] = (
            orig_pos.reshape(page_batch, seq).gather(1, src)[rows, cols].to(torch.int32)
        )
        self.log_retention[rows, dst] = (
            log_retention.reshape(page_batch, seq).gather(1, src)[rows, cols].float()
        )
        if self.key_bias is not None:
            assert key_bias is not None, "the key gate needs the chunk's key-side logits"
            self.key_bias[rows, dst] = key_bias.reshape(page_batch, seq).gather(1, src)[rows, cols].float()

        self._pos_tensor += added_lengths.reshape(page_batch).to(
            device=self.device, dtype=torch.int32
        )
        self.next_pos = int(self._pos_tensor.max())
        assert self.next_pos <= self.max_context_length, (
            f"prompt length {self.next_pos} exceeds max_context_length "
            f"{self.max_context_length}"
        )
        self.cumulative_length = self.next_pos
        # the append provisioned its own columns past the previous resync
        self._capacity_slots = None
        self._resync_block_columns()
        self._shrink_metadata_to_watermark()

    def repeat_rows(self, n: int):
        """Every batch row n times, in place: row b becomes rows b * n ..
        b * n + n - 1, so one prefill of a prompt serves its n continuations.
        Each copy owns its pages (decode writes and compacts rows
        independently). The new pool holds the copies' pages only: the
        prefill's free pages are not copied, and decode grows the pool as rows
        grow."""
        assert self.next_pos > 0, "repeat_rows copies a prefilled cache"
        src = (
            torch.arange(self.page_batch, device=self.device)
            .view(self.batch_size, 1, self.num_heads)
            .expand(-1, n, -1)
            .reshape(-1)
        )
        self._gather_page_rows(src)
        self.batch_size *= n

    def select_rows(self, rows: torch.Tensor):
        """Keep the given batch rows (ascending), in place: their pages move to
        a compact pool, so the memory of the dropped rows is released."""
        src = (
            rows.to(self.device, torch.long)[:, None] * self.num_heads
            + torch.arange(self.num_heads, device=self.device)
        ).reshape(-1)
        self._gather_page_rows(src)
        self.batch_size = int(rows.numel())

    def _gather_page_rows(self, src: torch.Tensor):
        """Page row i becomes the old page row src[i]: every row owns a copy of
        its used pages in a new pool that holds nothing else."""
        assert not self._graph_frozen and not self.memory_stats_enabled
        table = self.block_table[src]
        used = table != -1
        pages = table[used].to(torch.long)
        self.key_blocks = self.key_blocks.index_select(0, pages)
        self.value_blocks = self.value_blocks.index_select(0, pages)
        table[used] = torch.arange(pages.numel(), dtype=table.dtype, device=self.device)
        self.block_table = table
        self.free_page_ids = torch.empty(0, dtype=torch.int32, device=self.device)
        for name in (
            "cache_seq_lengths", "orig_pos", "log_retention", "key_bias",
            "_pos_tensor", "_capacity_slots",
        ):
            if getattr(self, name) is not None:
                setattr(self, name, getattr(self, name)[src])
        self.page_batch = int(src.numel())

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode_update(
        self,
        new_k: torch.Tensor,  # [batch, heads, 1, head_dim]
        new_v: torch.Tensor,
        new_blr: torch.Tensor | None,  # [batch, heads, 1, rank]
        new_key_bias: torch.Tensor | None = None,  # [batch, heads, 1] key-side keep logit
    ):
        """Enforce crossings landing at the current step, append the new token,
        then score this step's boundary against the next crossings' tokens."""
        if self.use_key_bias or self.gate_only:
            assert new_key_bias is not None, "the key gate needs the new token's key-side logit"
        batch, heads, seq_len, head_dim = new_k.size()
        assert seq_len == 1, f"decode_update expects a single token, got {seq_len}"
        if self.key_blocks is None:
            self.lazy_initialization(new_k)
            self._resync_block_columns()
        if self.orig_pos is None:
            self._init_metadata(cap=self.min_initial_context_length, dtype=new_k.dtype)

        page_batch = batch * heads
        assert page_batch == self.page_batch

        # k_top below is a sound eviction bound only while positions stay in range
        assert self.next_pos < self.max_context_length, (
            f"decode position {self.next_pos} reached max_context_length "
            f"{self.max_context_length}"
        )
        if self._graph_frozen:
            # past the frozen horizon positions outrun the freeze contract;
            # past the watermark budget an append could land beyond the
            # provisioned bucket — both would silently corrupt results
            assert self.next_pos < self._graph_pos_horizon, (
                f"decode position {self.next_pos} reached the graph decode "
                f"horizon {self._graph_pos_horizon}"
            )
            assert self._graph_safe_steps is None or self._graph_safe_steps > 0, (
                "frozen watermark budget exhausted — re-freeze before decoding"
            )
            if self._graph_safe_steps is not None:
                self._graph_safe_steps -= 1
        else:
            # amortized per-row block resync every block_size steps; the
            # watermark gates metadata capacity, the per-step kernel extent,
            # and the SDPA gather. A graph-frozen cache provisioned its
            # bucket at freeze, so no maintenance runs per step.
            if self.next_pos % self.block_size == 0 and self.next_pos > 0:
                self._resync_block_columns()
                self._refresh_eager_cap(self._max_len_ub + self.block_size + 1)
            self._max_len_ub += 1
            if self._active_cap is None or self._max_len_ub + 1 > self._active_cap:
                self._refresh_eager_cap(self._max_len_ub + 1)
            self._ensure_metadata_capacity(self._active_cap)

        if self._pos_tensor is None:
            self._pos_tensor = torch.full(
                (page_batch,), self.next_pos, dtype=torch.int32, device=self.device
            )
        elif self._pos_tensor.device != self.device:
            self._pos_tensor = self._pos_tensor.to(self.device)
        stats = None
        if self.memory_stats_enabled:
            assert not self._graph_frozen, "memory stats require eager decode"
            stats = self._memory_stats_for(page_batch, heads, self.device)
            stats.record_decode_events(
                positions=self._pos_tensor,
                orig_pos=self.orig_pos,
                log_retention=self.log_retention,
                cache_seq_lengths=self.cache_seq_lengths,
            )

        # every per-step kernel runs over the watermark slice: cost tracks the
        # compressed length, not the horizon (the slices are views, so writes
        # land in the base buffers and their addresses stay capture-stable)
        ac = self._active_cap
        if ac is None or ac > self.orig_pos.size(1):
            ac = self.orig_pos.size(1)
        _decode_step(
            positions=self._pos_tensor,
            new_k=new_k.reshape(page_batch, head_dim),
            new_v=new_v.reshape(page_batch, head_dim),
            new_blr=None if self.gate_only else new_blr.reshape(page_batch, self.rank),
            orig_pos=self.orig_pos[:, :ac],
            log_retention=self.log_retention[:, :ac],
            key_bias=None if self.key_bias is None else self.key_bias[:, :ac],
            new_key_bias=None if new_key_bias is None else new_key_bias.reshape(page_batch).float(),
            key_blocks=self.key_blocks,
            value_blocks=self.value_blocks,
            block_table=self.block_table,
            cache_seq_lengths=self.cache_seq_lengths,
            window=self.dms_window_size,
            block_size=self.block_size,
            # per-step eviction candidates have distinct original positions
            # congruent to the row position mod window, so a row at position p
            # has at most p // window of them; sound while p < max_context_length.
            # gate_only: a token can die at its first crossing only, one per row per step; the
            # second lane stays padded (the compiled searchsorted rejects a one-element search)
            k_top=min(ac, 2) if self.gate_only else min(ac, self.max_context_length // self.dms_window_size + 1),
            score_scale=self.score_scale,
            initial_alpha_bias=self.initial_alpha_bias,
            tau=self.tau,
            gate_only=self.gate_only,
        )
        if stats is not None:
            stats.record_decode_occupancy(
                positions=self._pos_tensor,
                orig_pos=self.orig_pos,
                cache_seq_lengths=self.cache_seq_lengths,
            )
        self._pos_tensor += 1
        self.next_pos += 1
        self.cumulative_length += 1

    def _resync_block_columns(self):
        """Amortized host sync: allocate and free block-table columns per row
        so physical allocation tracks each row's compressed length, plus one
        spare column that covers the at-most-block_size growth until the next
        resync (a row grows by one slot per step). Slots at or above a row's
        length are dead (compaction keeps live slots below it), so freed
        pages hold no data."""
        assert self.cache_seq_lengths is not None
        lengths = self.cache_seq_lengths.to(torch.int64)
        # a row past the capacity the previous resync provisioned means an
        # append hit an unallocated column (silent KV corruption); detect it
        # here, at the host sync already being paid, never on the decode path
        if self._capacity_slots is not None:
            assert bool((lengths <= self._capacity_slots).all()), (
                "cache rows outgrew their allocated block columns"
            )
        self._max_len_ub = max(int(lengths.max()), 1)
        target_cols = (torch.clamp(lengths, min=1) - 1) // self.block_size + 2
        self._capacity_slots = target_cols * self.block_size
        idx = torch.arange(self.block_table.size(1), device=self.device)
        want = idx[None, :] < target_cols[:, None]
        have = self.block_table != -1
        surplus = have & ~want
        pages = self.block_table[surplus]
        if pages.numel() > 0:
            self.free_page_ids = torch.cat([self.free_page_ids, pages.to(torch.int32)])
            self.block_table[surplus] = -1
        missing = want & ~have
        count = int(missing.sum())
        if count > 0:
            self.block_table[missing] = self._get_free_pages(count)

    def _fill_block_columns(self, needed_cols: int):
        """Uniform fill for the graph-frozen path: every row gets every column
        below needed_cols, so decode never needs allocation afterwards."""
        block_slice = self.block_table[:, :needed_cols]
        missing = block_slice == -1
        count = int(missing.sum())
        if count > 0:
            block_slice[missing] = self._get_free_pages(count)

    def update(self, key_states, value_states, cache_kwargs):
        raise NotImplementedError(
            "AtomMultiWindowCacheLayer is driven via prefill_pack/decode_update"
        )
