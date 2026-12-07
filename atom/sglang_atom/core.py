# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang's batches on the engine's multi-window memory, and the eviction model
maths, in plain torch (no SGLang import).

Rows: KV head h of the request in pool slot r is row r * kv_heads + h of every
layer's block table. An extend batch concatenates its requests' new tokens;
each request's tokens are one prefill chunk (atom.engine.prefill_chunk) on its
rows, starting at its prefix length, so SGLang's chunked prefill gives the
engine's chunks. A decode batch is one decode step over all its rows (each
row's due bucket at its queue's front: atom.engine.decode), then attention over
the rows' token slots through `attend` (flash_attn_with_kvcache's signature at
page size 1, the rows' slot ids in queue order the page table: SGLang's FA3 on
the GPU, `paged_attention` in torch). Decode runs with no read of the device and
in buffers of fixed size (its rows, positions and lanes, a page table as wide as
a row can grow), so SGLang can capture it in CUDA graphs; padded lanes (request
slot 0) leave the memory as it was. A request's token slots and list pages
return to the pool when its request slot is freed; `fork` gives requests their
own queues and R over another request's K/V slots.

Prompt sharing (`share` > 0): a request whose prompt others will share (a
`want`, recorded by the prefix cache) has its prefill split one token before the
prompt's end, where its memory is forked into a request slot of its own, a
`Checkpoint`. A request matched to it (`claim`) gets its own lists and R over
the checkpoint's K/V slots when its first extend begins, and extends the rest of
its prompt. After `budget` forks, or when evicted, the checkpoint drops its
holds, so a slot returns once no request holds it. Under `read_once` the group
holds its prompt group-major (atom.engine.share): the checkpoint's rows stay, as
its group's store (its bucket starts taken when it is made), until the last
request forked from it leaves; each request converts after its prompt's extend
(RefMem: its keep bits and R over the store, beside a queue of its own tokens;
one-shot: no state on the store) and goes back to a plain queue before any later
extend, and decode reads each store once for the group's lanes. Private forks (a
test reference) copy the K/V into fresh slots instead.

Admission counts dense tokens, as SGLang does: one token of a request is U =
layers x KV heads rows, so in the worst case (nothing evicted) U token slots
and U list entries; a forward growing its requests by n tokens takes at most
n U of each (list pages follow the entries: pool_sizes leaves every row its
partial pages). The `Ledger` bounds both counts on the host between reads of
the pool, and `census` recomputes every invariant from the rows.
"""

from array import array
from dataclasses import dataclass

import torch

from atom.engine import PagePool, fork_rows, free_rows, prefill_chunk
from atom.engine import fused as fused_engine
from atom.engine.decode import decode_step, listed, page_table, table_cols, write_rows
from atom.engine.share import (attend_group, convert, drop_lists, free_lanes, group_plan, held_store, lane_columns,
                              lane_entries, materialize, private_copy, release_holds, state_columns, store_starts)
from atom.engine.snapkv import keep_mask, row_budgets, snapkv_scores

_REMOVED = ("dms_multi_window_crossing_bias", "dms_multi_window_decider_decay", "dms_multi_window_sink_tokens",
            "dms_multi_window_eval_sink_tokens", "dms_multi_window_key_gate_first_crossing", "dms_beacon_ratio")


SINK_KEEP = 1.0e4  # a sink's keep logit: kept at its crossing under any tau
SNAPKV_WINDOW, SNAPKV_KERNEL = 32, 7  # SnapKV's observation window and vote pooling


@dataclass(frozen=True)
class Rule:
    """A student's inference-time eviction rule, resolved as the HF model resolves it."""

    window: int
    page_size: int
    score_scale: float
    initial_alpha_bias: float
    tau: float
    gate_only: bool  # one-shot: the key logit is the whole keep logit, nothing is scored
    key_gate: bool  # a key-side keep logit per token
    alpha_scale: float
    alpha_offset: float
    rms_norm_eps: float
    # a fixed rule's attention sinks (the SWA baseline, SWA(W, s) of arXiv 2608.28444: a one-shot
    # model whose gate closes every key, window W - s): the first `sinks` positions kept for good
    sinks: int = 0
    # SnapKV (a fixed rule whose gate keeps every key): at a request's first decode step each row keeps
    # this fraction of its prompt, its last SNAPKV_WINDOW positions and the most voted others
    snapkv: float = 0.0

    @classmethod
    def from_config(cls, config) -> "Rule":
        """From a student config (attributes or a dict). A config the engine does not
        implement fails here: dense students, per-layer gates, gates read
        from the query, removed multi-window knobs."""
        get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
        assert get("dms_window_size") is not None, "not an eviction student config (no dms_window_size)"
        assert get("dms_multi_window_enabled") and not get("dms_disable_eviction"), (
            "the plugin serves multi-window eviction; one-shot students load with dms_multi_window_enabled, "
            "dms_multi_window_gate_only and no scorer, dense models run on SGLang's own Qwen3")
        # a saved config may name the removed gate options: only the setting the models keep passes
        assert get("dms_separate_alpha", True) and get("dms_alpha_per", "head") == "head", (
            "the gate must be dms_proj_alpha, per head")
        for key in _REMOVED:
            assert not get(key), f"{key} is not implemented"
        gate_only = bool(get("dms_multi_window_gate_only"))
        sinks = int(get("dms_baseline_sinks") or 0)
        assert sinks >= 0 and (sinks == 0 or gate_only), "baseline sinks ride the one-shot path (a fixed rule)"
        snapkv = float(get("dms_baseline_snapkv") or 0.0)
        assert snapkv == 0 or (0 < snapkv <= 1 and gate_only and not sinks
                               and float(get("dms_initial_alpha_offset")) >= SINK_KEEP), (
            "SnapKV rides the one-shot path, every key kept until its compaction (the gate open)")
        assert gate_only or get("dms_multi_window_scorer") == "qk", "the multi-window scorer must be qk"
        eval_tau = get("dms_multi_window_eval_tau")
        return cls(
            window=int(get("dms_window_size")), page_size=int(get("dms_paged_attention_block_size")),
            score_scale=float(get("dms_multi_window_score_scale")),
            initial_alpha_bias=float(get("dms_multi_window_initial_alpha_bias")),
            tau=float(get("dms_tau") if eval_tau is None else eval_tau), gate_only=gate_only,
            key_gate=gate_only or bool(get("dms_multi_window_key_gate")), alpha_scale=float(get("dms_alpha_scale")),
            alpha_offset=float(get("dms_initial_alpha_offset")), rms_norm_eps=float(get("rms_norm_eps")), sinks=sinks,
            snapkv=snapkv)

    def engine_kwargs(self) -> dict:
        return dict(window=self.window, score_scale=self.score_scale, initial_alpha_bias=self.initial_alpha_bias,
                    tau=self.tau, gate_only=self.gate_only)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The HF Qwen3RMSNorm, op for op."""
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


def key_logit(residual: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor,
              proj_bias: torch.Tensor | None, rule: Rule) -> torch.Tensor:
    """The key-side keep logit [kv_heads, T] of tokens [T, hidden] from the layer's
    pre-norm residual: minus the one-shot gate's close logit, with its offset under
    gate_only (the whole keep logit, float32), without it for the multi-window key
    gate (model dtype), as the HF model computes them at inference."""
    gate = torch.nn.functional.linear(rms_norm(residual, norm_weight, rule.rms_norm_eps), proj_weight, proj_bias)
    gate = gate * rule.alpha_scale
    if rule.gate_only:
        return (-(gate - rule.alpha_offset).float() * 1.0).t()
    return (-gate).t()


def qk_feature(q: torch.Tensor, scorer: torch.Tensor) -> torch.Tensor:
    """The qk scorer's decision feature [kv_heads, T, head_dim]: F q, q the GQA-mean
    post-RoPE query of each KV head's group, from queries [T, heads * head_dim]."""
    kv_heads, head_dim = scorer.size(0), scorer.size(-1)
    q_mean = q.view(q.size(0), kv_heads, -1, head_dim).transpose(0, 1).mean(dim=2)
    return torch.einsum("bhsd,hde->bhse", q_mean[None], scorer)[0]


def paged_attention(q, k_cache, v_cache, *, cache_seqlens, page_table, softmax_scale, causal=True):
    """flash_attn_with_kvcache's paged decode in fp32 torch: q [rows, 1, gqa, head_dim]
    over each row's first cache_seqlens tokens of pages [pages, page, 1, head_dim]
    (the memory's token slots are pages of one token, its page table slot ids)."""
    rows, _, _, head_dim = q.shape
    page = k_cache.size(1)
    cols = max(-(-int(cache_seqlens.max()) // page), 1)
    tab = page_table[:, :cols].long()
    keys = k_cache[tab].reshape(rows, cols * page, head_dim).float()
    values = v_cache[tab].reshape(rows, cols * page, head_dim).float()
    scores = torch.einsum("bqgd,bkd->bgqk", q.float(), keys) * softmax_scale
    valid = torch.arange(cols * page, device=q.device)[None, :] < cache_seqlens[:, None]
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    return torch.einsum("bgqk,bkd->bqgd", torch.nan_to_num(scores.softmax(-1)), values).to(q.dtype)


def partial_pages(entries_per_slot: int) -> int:
    """Partly filled list pages a row may hold: its queue's two ends, and with prompt
    sharing a group lane's last state page."""
    return 3 if entries_per_slot > 1 else 2


def pool_sizes(budget: int, head_dim: int, dtype: torch.dtype, rule: Rule, rows: int,
               entries_per_slot: int = 1) -> tuple[int, int]:
    """Token slots and list pages (the sinks aside) that fit `budget` bytes: per
    slot K, V, position, holder count and, with the multi-window key gate, the
    key logit; per list entry a slot id and R. `entries_per_slot` entries per slot
    (prompt sharing: a prompt's slots are listed by its store and held by each
    request forked from it, a RefMem lane's keep bits and R taking an entry each),
    plus partial_pages for each of `rows` rows."""
    slot = 2 * head_dim * torch.empty((), dtype=dtype).element_size() + 8 + (4 if rule.key_gate and not rule.gate_only else 0)
    entry, page = 8, 8 * rule.page_size
    reserve = partial_pages(entries_per_slot) * rows
    slots = max((budget - slot - (reserve + 1) * page) // (slot + entries_per_slot * entry), 0)
    return slots, -(-slots * entries_per_slot // rule.page_size) + reserve


class Ledger:
    """A host bound on the pool's free token slots and live list entries: the
    counts of the last snapshot minus the worst-case charge of every forward
    launched after it. A forward takes at most its charge and a free counts only
    once a later snapshot shows it, so the free slots and the room for entries
    never exceed the truth."""

    def __init__(self, slots: int, entries: int):
        self.slots, self.entries = slots, entries  # the pool's slots and the entries its list pages hold
        self.free, self.used = slots, 0  # the snapshot: free slots, live entries
        self.pending = []  # (forward, slots, entries) charged after the snapshot
        self.launched = self.changes = 0  # forwards charged; charges and frees
        self.exact = True  # nothing charged or freed since the snapshot

    def snapshot(self, free: int, used: int, through: int):
        """The pool as it stood once forward `through` and every earlier one had run."""
        self.free, self.used = free, used
        self.pending = [c for c in self.pending if c[0] > through]
        self.exact = not self.pending

    def room(self) -> tuple[int, int]:
        """The free slots and the room for entries the estimate guarantees."""
        return (self.free - sum(c[1] for c in self.pending),
                self.entries - self.used - sum(c[2] for c in self.pending))

    def fits(self, slots: int, entries: int) -> bool:
        free, room = self.room()
        return slots <= free and entries <= room

    def charge(self, slots: int, entries: int):
        """A forward launched with this worst case."""
        self.launched += 1
        self.changes += 1
        self.pending.append((self.launched, slots, entries))
        self.exact = False

    def freed(self):
        self.changes += 1
        self.exact = False


def prompt_key(tokens, length: int, salt: str | None = None) -> bytes:
    """A prompt prefix as a dictionary key: its first `length` token ids (and a
    namespace, e.g. SGLang's cache salt)."""
    head = tokens[:length]
    ids = head.tobytes() if isinstance(head, array) else array("q", head).tobytes()
    return ids + (b"\0" + salt.encode() if salt else b"")


class Checkpoint:
    """A prompt's memory after its first `length` tokens, in a request slot of its
    own. While `holding` it holds its K/V slots and may be forked: `budget` more
    claims; `claims` forks claimed and not yet made; `locks` the requests matched
    to it and not yet released (it is not evicted under them); `members` the live
    requests forked from it."""

    def __init__(self, slot: int, length: int, budget: int, order: int):
        self.slot, self.length, self.budget, self.order = slot, length, budget, order
        self.entries = 0  # its list entries over every row
        self.claims = self.locks = 0
        self.holding = True
        self.members = set()
        self.key = None  # the prefix cache's key, once registered


def _made_as(t: torch.Tensor) -> tuple:
    """A just-constructed tensor's contents, as ("fill", value) or ("range", None) (its
    flat index); anything else fails: `Memory.reinit` could not restore it."""
    flat = t.reshape(-1).to(torch.int64 if t.dtype == torch.bool else t.dtype)  # bool tensors are small
    if flat.numel() == 0:
        return "fill", 0
    low, high = torch.aminmax(flat)  # no temporary the size of the K/V pool
    if bool(low == high):
        return "fill", bool(low) if t.dtype == torch.bool else low.item()
    assert torch.equal(flat, torch.arange(flat.numel(), dtype=flat.dtype, device=flat.device)), (
        f"a memory tensor of shape {tuple(t.shape)} is neither a fill nor a range")
    return "range", None


def attend_group_torch(q, pool, table, lengths, heads, rows, buffers, scale, *, kv_heads, group, gate_only):
    """The group attention in torch (atom.engine.share.attend_group; atom.engine.fused.attend's signature)."""
    return attend_group(q, pool, table, lengths, heads, rows, group[0], scale, gate_only=gate_only)


class Memory:
    """Every layer's multi-window memory for SGLang's request slots; with
    `compiled`, the decode step's index work runs as one compiled graph
    (atom.engine.decode.decode_step). With `share` (the most requests one prompt's
    checkpoint serves), prompt sharing; with `read_once`, each group holds its
    prompt group-major and decode reads each store once per step (`attend_group`,
    atom.engine.fused.attend's signature). With `fused`, a decode layer is the fused
    step, attention and merge (atom.engine.fused: the same memory, each row read in
    place; `attend`, `table_of` and `attend_group` unused), and decode takes the key
    gate's projection (`gate`) in place of the key logit."""

    def __init__(self, rule: Rule, *, num_layers: int, kv_heads: int, head_dim: int, num_pages: int,
                 max_requests: int, max_context_length: int, dtype: torch.dtype, device, attend=None,
                 table_of=page_table, num_slots: int | None = None, compiled: bool = False, share: int = 0,
                 read_once: bool = False, private_forks: bool = False, gqa: int = 1, attend_group=None,
                 fused: bool = False, prefill_chunk: int | None = None):
        self.rule, self.kv_heads, self.max_context_length = rule, kv_heads, max_context_length
        # the engine's prefill chunk: a batched extend gathers no more keys than one such chunk does
        self.prefill_chunk = prefill_chunk if prefill_chunk and prefill_chunk > 0 else None
        self.pool = PagePool(num_pages, rule.page_size, head_dim, dtype, device,
                             key_bias=rule.key_gate and not rule.gate_only, num_slots=num_slots)
        # request slot 0 is SGLang's padding slot; checkpoints take the slots past the requests'
        self.share_fanout, self.read_once, self.private_forks = share, bool(share and read_once), private_forks
        slots = max_requests + 1 + (max_requests if share else 0)
        rows, cols = slots * kv_heads, table_cols(max_context_length, rule.window, rule.page_size)
        self.tables = torch.full((num_layers, rows, cols), self.pool.sink, dtype=torch.int32, device=device)
        self.lengths = torch.zeros((num_layers, rows), dtype=torch.int32, device=device)
        self.heads = torch.zeros((num_layers, rows), dtype=torch.int32, device=device)
        self.kv_range = torch.arange(kv_heads, device=device)
        self.attend = attend or paged_attention
        self.table_of, self.compiled = table_of, compiled
        # a decode batch's rows, positions and lanes, and its attention page table
        lanes, decoded = max_requests + 1, (max_requests + 1) * kv_heads
        self.decode_rows = torch.zeros(decoded, dtype=torch.long, device=device)
        self.decode_positions = torch.zeros(decoded, dtype=torch.int32, device=device)
        self.decode_active = torch.zeros(decoded, dtype=torch.bool, device=device)
        # the page tables for FA3, as wide as a row can grow; the fused and the group
        # attention read the rows in place
        width = 0 if fused or self.read_once else cols * rule.page_size
        self.page_tables = torch.zeros((decoded, width), dtype=torch.int32, device=device)
        self.fused = None
        if fused or self.read_once:
            self.fused = fused_engine.Buffers(decoded, max_context_length // rule.window + 1, gqa, head_dim, device)
        if fused:
            fused_engine.prepare(rule.tau, device)
        self.use_fused = fused
        self.live = set()  # request slots holding memory
        assert not (rule.snapkv and share), "SnapKV compacts each request's own prompt: no prompt sharing"
        self.observed = {}  # SnapKV: a prompt's last queries per layer and the softmax scale, until its compaction
        self.host_slots = None  # the planned forward's request slots on the host (the allocator's), else None
        self.plan = None
        self.unit = num_layers * kv_heads  # rows per request: one dense token's worst case
        # entries the list pages hold beyond the rows' partial pages
        partial = 3 if share else 2
        self.ledger = Ledger(self.pool.num_slots, max(rule.page_size * (num_pages - partial * num_layers * rows), 0))
        self.started = 0  # the forwards charged before the last begin (all run by the next read of the pool)
        self.reads = 0  # host synchronizations of the ledger
        # prompt sharing: checkpoints by slot, the registered ones by (length, key); requests whose
        # prompt end makes one (rid -> (prompt length, budget)), checkpoints made but not registered
        # (rid -> checkpoint), claimed forks (request slot -> checkpoint), the forked requests' groups
        self.free_holders = list(range(max_requests + 1, slots))
        self.checkpoints, self.index, self.want, self.made, self.forking, self.member_of = {}, {}, {}, {}, {}, {}
        self.pending = []  # (request, checkpoint) matched at allocation, its slot not yet known
        self.made_count = 0  # checkpoints made, their order for eviction
        self.stats = dict(checkpoints=0, forks=0, released=0, evicted=0, skipped=0)
        self.group_of = torch.full((slots,), -1, dtype=torch.int32, device=device)
        self.converted = {}  # request slots holding their prompt group-major -> their state entries
        if self.read_once:
            # each checkpoint's bucket starts (its store's), rows from the first checkpoint's
            self.store_base = (max_requests + 1) * kv_heads
            self.starts = torch.zeros((num_layers, max_requests * kv_heads, rule.window + 2), dtype=torch.int32,
                                      device=device)
            self.store_rows = torch.zeros(decoded, dtype=torch.int32, device=device)
            self.lane_group, self.leader, self.count = (torch.zeros(lanes, dtype=torch.int32, device=device)
                                                        for _ in range(3))
            self.members = torch.zeros(lanes * lanes + 1, dtype=torch.int32, device=device)
            self.attend_group = attend_group or attend_group_torch
        # released (SGLang's release_memory_occupation): the device memory is gone, so the host
        # bookkeeping alone runs (all of it free) until `reinit` on resume
        self.paused = False
        # a round's decode reads (the memory report's): after each decode step, every live request's
        # memory (the mean over layers and kv heads) and
        # its dense counterpart (the tokens a full cache holds then: its position + 1), summed over
        # the requests and steps. Counted only without read_once, where a request's rows hold its
        # whole memory (read once, its prompt sits in the group's store)
        self.read_kept = torch.zeros((), dtype=torch.float64, device=device)
        self.read_dense = torch.zeros((), dtype=torch.float64, device=device)
        self.read_steps = torch.zeros((), dtype=torch.float64, device=device)
        self._made = [(t, _made_as(t)) for t in self._tensors()]

    def _tensors(self) -> list:
        """Every device tensor the memory holds (the pool's, its free stacks', its own, the
        fused decode's buffers), as constructed."""
        out = []
        for holder in (self, self.pool, self.pool.slots, self.pool.pages, *([] if self.fused is None else [self.fused])):
            for value in vars(holder).values():
                for t in value if isinstance(value, tuple) else (value,):
                    if isinstance(t, torch.Tensor) and not any(t is o for o in out):
                        out.append(t)
        return out

    def reinit(self):
        """Every device tensor as constructed (its contents were lost while released): a
        fresh, empty memory under the same addresses, which CUDA graphs keep reading."""
        for t, (kind, value) in self._made:
            if kind == "fill":
                t.fill_(value)
            else:
                t.copy_(torch.arange(t.numel(), dtype=t.dtype, device=t.device).view_as(t))
        self.plan = None
        self.ledger.freed()

    def rows(self, slot: int) -> torch.Tensor:
        return slot * self.kv_heads + self.kv_range

    def begin(self, batch):
        """Once per eager forward, from SGLang's batch metadata (ForwardBatch field
        names): `begin_host`, then a decode batch's `plan_decode`."""
        self.begin_host(batch)
        if batch.forward_mode.is_decode():
            self.plan_decode(batch.req_pool_indices, batch.positions)

    def begin_host(self, batch):
        """Once per forward, on the host alone (no read of the device; an extend's
        forks and checkpoint plans read the pool). Fails on a first chunk on a slot
        that still holds memory, or a later chunk on a slot that holds none and has
        no fork claimed; a pool that ran short fails at the next read of the ledger
        or census. A decode batch's plan is `plan_decode`'s (under CUDA graphs,
        recorded in the graph). A read of the pool while planning counts the forwards
        begun before this one as run, this one's charge kept. Under SnapKV a decode batch
        first compacts the prompts of its requests' first steps (eager, before a replay)."""
        mode = batch.forward_mode
        self.plan = None
        if mode.is_idle() or mode.is_decode():
            if self.observed and mode.is_decode():
                slots = self.host_slots if self.host_slots is not None else batch.req_pool_indices.tolist()
                for slot in slots:
                    if slot in self.observed:
                        self._compact(slot)
            self.started = self.ledger.launched
            return
        if mode.is_extend() and not mode.is_mixed():
            slots = batch.req_pool_indices_cpu
            slots = (batch.req_pool_indices if slots is None else slots).tolist()
            rids = getattr(batch, "rids", None) or [None] * len(slots)
            pieces, lo = [], 0
            for slot, rid, prefix, count in zip(slots, rids, batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu):
                prefix, count = int(prefix), int(count)
                if prefix and slot not in self.live and slot in self.forking:
                    self._fork_in(slot, prefix)
                if (prefix == 0) == (slot in self.live):
                    raise RuntimeError(f"slot {slot}: extend from {prefix} but its memory is "
                                       f"{'held' if slot in self.live else 'gone'}")
                self.live.add(slot)
                pieces.append((slot, prefix, lo, lo + count, self._plan_checkpoint(rid, prefix, count)))
                lo += count
            self.started = self.ledger.launched
            self.plan = ("extend", pieces)
        else:
            raise NotImplementedError(f"forward mode {mode} is not served")

    def plan_decode(self, req_pool_indices: torch.Tensor, positions: torch.Tensor):
        """A decode batch's rows, positions and active lanes in the fixed buffers, by
        device ops alone (recordable in a CUDA graph): request slot 0, SGLang's
        padding, is inactive. Read once: each lane's group (the checkpoint it was
        forked from), the groups' leaders and lanes, and each row's store rows."""
        # the previous step's takes (the fused step takes inside its kernel) in the low-water marks
        self.pool.slots.observe()
        self.pool.pages.observe()
        slots = req_pool_indices.long()
        b, n = slots.numel(), slots.numel() * self.kv_heads
        rows, pos, active = self.decode_rows[:n], self.decode_positions[:n], self.decode_active[:n]
        rows.copy_((slots[:, None] * self.kv_heads + self.kv_range).reshape(-1))
        pos.copy_(positions.to(torch.int32).repeat_interleave(self.kv_heads))
        active.copy_((slots != 0).repeat_interleave(self.kv_heads))
        self.plan = ("decode", rows, pos, active)
        if self.read_once:
            group = torch.where(slots != 0, self.group_of[slots], -1)
            self.lane_group[:b].copy_(group)
            leader, count, members = group_plan(self.lane_group[:b], self.members)
            self.leader[:b].copy_(leader.to(torch.int32))
            self.count[:b].copy_(count)
            self.store_rows[:n].copy_(torch.where(group[:, None] >= 0, group[:, None] * self.kv_heads + self.kv_range,
                                                  -1).reshape(-1))
            self.plan += ((self.lane_group[:b], self.leader[:b], self.count[:b], members), self.store_rows[:n])

    def extend(self, layer: int, q, k, v, feature, key_bias, scale: float) -> torch.Tensor:
        """q [T, heads * head_dim], k and v [T, kv_heads, head_dim], feature
        [kv_heads, T, head_dim] or None, key_bias [kv_heads, T] or None -> [T, heads * head_dim].
        A request whose prompt end makes a checkpoint prefills in two chunks around it.
        Read once, a request forked from a checkpoint extends a plain queue (a converted
        one goes back to one first) and converts after its chunk. Consecutive requests of
        one start and length (a group's forks) prefill and convert in one call each."""
        kind, pieces = self.plan
        assert kind == "extend", kind
        self._check_inputs(feature, key_bias)
        if self.rule.sinks:
            key_bias = self._keep_sinks(pieces, key_bias)
        q = q.view(q.size(0), self.kv_heads, -1, k.size(-1))
        if self.rule.snapkv:
            self._observe(layer, pieces, q, scale)
        table, lengths, heads = self.tables[layer], self.lengths[layer], self.heads[layer]
        if layer == 0:
            # every layer's longest row of each request in one read: a layer's lengths stand as
            # the previous forward left them until its own turn
            rows = torch.stack([self.rows(slot) for slot, *_ in pieces])
            self.longest = self.lengths[:, rows].amax(-1).tolist()
        outs, engine = [], dict(scale=scale, fused=self.use_fused, **self.rule.engine_kwargs())
        i = 0
        while i < len(pieces):
            slot, start, lo, hi, cut = pieces[i]
            if not self._plain(pieces[i]):
                rows = self.rows(slot)
                lane = self.read_once and slot in self.member_of
                materialized = lane and slot in self.converted
                if materialized:
                    materialize(self.pool, table, lengths, heads, rows, self.rows(self.member_of[slot].slot),
                                self._fill(start), window=self.rule.window, gate_only=self.rule.gate_only)
                bounds = [lo, hi] if cut is None else [lo, lo + cut[0], hi]
                for a, b in zip(bounds, bounds[1:]):
                    if a < b:
                        out = prefill_chunk(
                            self.pool, table, lengths, heads, rows, start + a - lo,
                            q[a:b].permute(1, 2, 0, 3), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),
                            None if feature is None else feature[:, a:b],
                            None if key_bias is None else key_bias[:, a:b],
                            **engine, longest=None if materialized or a > lo else self.longest[layer][i])
                        outs.append(out.permute(2, 0, 1, 3).reshape(b - a, -1))
                    if cut is not None and b == lo + cut[0]:
                        self._take_checkpoint(layer, rows, *cut[1:])
                if lane:
                    self._convert(layer, table, lengths, heads, [slot], start + hi - lo)
                i += 1
                continue
            # a run of plain pieces of one start and length (a group's forks): one chunk for all,
            # within the keys one prefill chunk of the longest memory gathers (each row gathers its
            # memory's keys and values, so a run of n pieces gathers n times one piece's)
            j = i + 1
            while (j < len(pieces) and self._plain(pieces[j]) and pieces[j][1] == start
                   and pieces[j][3] - pieces[j][2] == hi - lo and self._fits(i, j + 1, layer, hi - lo)):
                j += 1
            run, count = pieces[i:j], hi - lo
            part = lambda t, f: None if t is None else torch.cat([f(t, a, b) for _, _, a, b, _ in run])
            out = prefill_chunk(
                self.pool, table, lengths, heads, torch.cat([self.rows(s) for s, *_ in run]), start,
                part(q, lambda t, a, b: t[a:b].permute(1, 2, 0, 3)), part(k, lambda t, a, b: t[a:b].transpose(0, 1)),
                part(v, lambda t, a, b: t[a:b].transpose(0, 1)), part(feature, lambda t, a, b: t[:, a:b]),
                part(key_bias, lambda t, a, b: t[:, a:b]), **engine, longest=max(self.longest[layer][i:j]))
            outs += [o.permute(2, 0, 1, 3).reshape(count, -1) for o in out.split(self.kv_heads)]
            lanes = [s for s, *_ in run if self.read_once and s in self.member_of]
            if lanes:
                self._convert(layer, table, lengths, heads, lanes, start + count)
            i = j
        if layer == self.tables.size(0) - 1 and self.pool.k.is_cuda:
            # the extend's eager temporaries grow with the memory chunk after chunk, so the
            # caching allocator would keep a block of every size: their memory goes back
            torch.cuda.empty_cache()
        return torch.cat(outs)

    def _keep_sinks(self, pieces, key_bias: torch.Tensor) -> torch.Tensor:
        """The rule's sinks: the keep logit of every token at a position below rule.sinks set to
        keep (positions from the plan, on the host: a prompt's first chunk holds them all)."""
        assert key_bias is not None, "baseline sinks need the key logit (the one-shot path)"
        out = None
        for _, start, lo, hi, _ in pieces:
            n = min(hi - lo, self.rule.sinks - start)
            if n > 0:
                out = key_bias.clone() if out is None else out
                out[:, lo:lo + n] = SINK_KEEP
        return key_bias if out is None else out

    def _observe(self, layer: int, pieces, q: torch.Tensor, scale: float):
        """SnapKV: each prompt's last SNAPKV_WINDOW queries of the layer [kv_heads, n, gqa, head_dim],
        carried across its chunks."""
        for slot, start, lo, hi, _ in pieces:
            if layer == 0 and start == 0:
                self.observed[slot] = ([None] * self.tables.size(0), scale)
            seen = self.observed[slot][0]
            tail = q[max(lo, hi - SNAPKV_WINDOW):hi].transpose(0, 1)
            seen[layer] = (tail if seen[layer] is None else torch.cat([seen[layer], tail], 1))[:, -SNAPKV_WINDOW:].clone()

    def _compact(self, slot: int):
        """SnapKV before the request's first decode step (atom.engine.snapkv):
        each row keeps its prompt's last SNAPKV_WINDOW positions and the others its last queries vote
        for most, ceil(rule.snapkv * the prompt's length) in all; the rest goes back to the pool."""
        seen, scale = self.observed.pop(slot)
        rows = self.rows(slot)
        for layer, obs in enumerate(seen):
            table, lengths, heads = self.tables[layer], self.lengths[layer], self.heads[layer]
            _, ids, r, live, _ = listed(self.pool, table, lengths, heads, rows)
            pos = torch.where(live, self.pool.pos[ids.long()], torch.iinfo(torch.int32).max)
            order = pos.argsort(dim=1)  # entry j holds position j: every prompt key is kept until now
            ids, r, live, pos = (t.gather(1, order) for t in (ids, r, live, pos))
            count = live.sum(1)
            votes = snapkv_scores(obs, self.pool.k[ids.long()].reshape(*ids.shape, -1), count, scale, SNAPKV_KERNEL)
            keep = keep_mask(votes, count, row_budgets(count, None, self.rule.snapkv, SNAPKV_WINDOW), SNAPKV_WINDOW)
            self.pool.release(ids, live & ~keep)
            write_rows(self.pool, table, lengths, heads, rows, ids, r, pos, keep, count, window=self.rule.window)
        self.ledger.freed()

    def _fill(self, value: int) -> torch.Tensor:
        return torch.full((self.kv_heads,), value, dtype=torch.long, device=self.lengths.device)

    def _fits(self, i: int, j: int, layer: int, count: int) -> bool:
        """Pieces i..j-1 in one prefill call gather no more keys than one prefill chunk of
        their longest memory (always without the engine's chunk size)."""
        if self.prefill_chunk is None:
            return True
        longest = max(self.longest[layer][i:j])
        return (j - i) * (longest + count) <= longest + max(self.prefill_chunk, count)

    def _plain(self, piece) -> bool:
        """An extend piece with no checkpoint inside it and no group lane to materialize first."""
        slot, _, _, _, cut = piece
        return cut is None and not (self.read_once and slot in self.member_of and slot in self.converted)

    def _convert(self, layer: int, table, lengths, heads, lanes: list, next_pos: int):
        """Group lanes (forks of their checkpoints, after their extend) become lanes of their stores."""
        cks = [self.member_of[slot] for slot in lanes]
        convert(self.pool, table, lengths, heads, torch.cat([self.rows(slot) for slot in lanes]),
                torch.cat([self.rows(ck.slot) for ck in cks]), torch.cat([self._fill(ck.length) for ck in cks]),
                self._fill(next_pos).repeat(len(lanes)), window=self.rule.window, gate_only=self.rule.gate_only)
        if layer == self.tables.size(0) - 1:
            for slot, ck in zip(lanes, cks):
                self.converted[slot] = 0 if self.rule.gate_only else ck.entries

    def _group(self, layer: int):
        """The decode step's group argument (atom.engine.decode.decode_step), or None."""
        if not self.read_once:
            return None
        return self.plan[5], self.starts[layer], self.store_base

    def decode(self, layer: int, q, k, v, feature, key_bias, scale: float, gate=None) -> torch.Tensor:
        """q [B, heads * head_dim], k and v [B, kv_heads, head_dim], feature
        [kv_heads, B, head_dim] or None, key_bias [kv_heads, B] or None -> [B, heads * head_dim];
        fused, `gate` [B, kv_heads] (bfloat16) the key gate's projection in place of key_bias.
        After the last layer (every layer's memory updated for the step), the step's reads are
        counted without read_once (device ops on the plan's buffers: recordable in a CUDA graph)."""
        out = self._decode(layer, q, k, v, feature, key_bias, scale, gate)
        if layer == self.lengths.size(0) - 1 and not self.read_once:
            self._count_reads()
        return out

    def _count_reads(self):
        _, rows, positions, active = self.plan[:4]
        live = active.double()
        held = self.lengths[:, rows].sum(0).double()
        self.read_kept += (held * live).sum() / (self.lengths.size(0) * self.kv_heads)
        self.read_dense += ((positions.double() + 1) * live).sum() / self.kv_heads
        self.read_steps += live.sum() / self.kv_heads

    def reset_reads(self):
        """A round starts: its decode reads from zero (read once: nothing to reset)."""
        if not self.read_once:
            for t in (self.read_kept, self.read_dense, self.read_steps):
                t.zero_()

    def reads_line(self) -> str:
        """The round's decode reads for the memory report ('' read once or before any decode step)."""
        if self.read_once:  # nothing counted, nothing read from the device
            return ""
        kept, dense, steps = (float(t) for t in (self.read_kept, self.read_dense, self.read_steps))
        if kept <= 0:
            return ""
        return (f"; decode reads kept {kept:.6f} dense {dense:.6f} over {steps:.0f} request steps "
                f"(ratio {dense / kept:.4f})")

    def _decode(self, layer: int, q, k, v, feature, key_bias, scale: float, gate=None) -> torch.Tensor:
        kind, rows, positions, active = self.plan[:4]
        assert kind == "decode", kind
        if self.use_fused:
            return self._decode_fused(layer, q, k, v, feature, key_bias, gate, scale)
        self._check_inputs(feature, key_bias)
        n, head_dim = rows.numel(), k.size(-1)
        table, lengths, heads = self.tables[layer], self.lengths[layer], self.heads[layer]
        decode_step(
            self.pool, table, lengths, heads, rows, positions, k.reshape(n, head_dim), v.reshape(n, head_dim),
            None if key_bias is None else key_bias.t().reshape(n),
            None if feature is None else feature.transpose(0, 1).reshape(n, head_dim),
            max_context_length=self.max_context_length, active=active, compiled=self.compiled,
            group=self._group(layer), **self.rule.engine_kwargs())
        if self.read_once:
            # each store read once for its group's lanes, each lane's own queue on its own, merged
            groups, store_rows = self.plan[4:]
            out = self.attend_group(q.reshape(n, -1, head_dim), self.pool, table, lengths, heads, rows, self.fused,
                                    scale, kv_heads=self.kv_heads, group=(store_rows,) + groups,
                                    gate_only=self.rule.gate_only)
            return out.reshape(q.size(0), -1)
        # the page table at page size 1, as wide as a row can grow: each row's slot ids
        # (an empty padded row reads the sink slot, so its attention stays finite)
        page_table = self.page_tables[:n]
        self.table_of(self.pool, table, lengths, heads, rows, page_table)
        out = self.attend(q.reshape(n, 1, -1, head_dim), self.pool.k, self.pool.v,
                          cache_seqlens=lengths[rows].clamp(min=1), page_table=page_table, softmax_scale=scale,
                          causal=True)
        return out.reshape(q.size(0), -1)

    def _decode_fused(self, layer: int, q, k, v, feature, key_bias, gate, scale: float) -> torch.Tensor:
        """decode on the fused kernels: the step, the attention (each store read once), the merge."""
        _, rows, positions, active = self.plan[:4]
        assert gate is None or key_bias is None, "the key logit or the gate's projection, not both"
        self._check_inputs(feature, key_bias if gate is None else gate)
        b, n, head_dim = q.size(0), rows.numel(), k.size(-1)
        table, lengths, heads = self.tables[layer], self.lengths[layer], self.heads[layer]
        k, v = k.reshape(b, self.kv_heads, head_dim), v.reshape(b, self.kv_heads, head_dim)
        logit = gate if gate is not None else k[:, :, 0] if key_bias is None else key_bias.t()
        feature = None if feature is None else feature.transpose(0, 1)
        fused_engine.decode_step(
            self.pool, table, lengths, heads, rows, positions, k, v, logit, feature, self.fused,
            max_context_length=self.max_context_length, active=active, settle=False, group=self._group(layer),
            gate=None if gate is None else (self.rule.alpha_scale, self.rule.alpha_offset), **self.rule.engine_kwargs())
        q = q.reshape(n, -1, head_dim).contiguous()
        group = None
        if self.read_once:
            groups, store_rows = self.plan[4:]
            group = (store_rows,) + groups
        out = fused_engine.attend(q, self.pool, table, lengths, heads, rows, self.fused, scale, kv_heads=self.kv_heads,
                                  group=group, gate_only=self.rule.gate_only)
        return out.reshape(b, -1)

    def _check_inputs(self, feature, key_bias):
        assert (feature is None) == self.rule.gate_only, "the qk decision feature is missing or unexpected"
        assert (key_bias is None) != self.rule.key_gate, "the key logit is missing or unexpected"

    def _rows_all_layers(self, slots: list[int]) -> torch.Tensor:
        """[layers, len(slots) * kv_heads]: the request slots' rows of every layer in the flattened tables."""
        rows = torch.cat([self.rows(slot) for slot in slots])
        return torch.arange(self.tables.size(0), device=rows.device)[:, None] * self.tables.size(1) + rows

    def _flat(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.tables.view(-1, self.tables.size(-1)), self.lengths.view(-1), self.heads.view(-1)

    def fork(self, src: int, dsts: list[int]):
        """Each request slot of `dsts` (holding no memory) gets src's memory in every
        layer (src a request or a checkpoint, not a converted request): its own queues
        and R over src's K/V slots, each slot one holder more (private forks: copies of
        them). The copies then decode independently, each exactly as a private copy would."""
        assert (src in self.live or src in self.checkpoints) and src not in dsts and not self.live & set(dsts), (src, dsts)
        assert src not in self.converted, "a converted request is forked from its plain queues"
        dst_rows = self._rows_all_layers(dsts).reshape(-1)
        fork_rows(self.pool, *self._flat(), self._rows_all_layers([src]).repeat(1, len(dsts)).reshape(-1), dst_rows)
        if self.private_forks:
            private_copy(self.pool, *self._flat(), dst_rows)
        self.live.update(dsts)

    def free(self, slot: int):
        """The request slot's memory in every layer: each of its token slots one holder
        less (back to the pool at none), its list pages back to the pool; a fork
        claimed for it is dropped, and it leaves its group (a converted request drops
        the store entries it holds)."""
        rows = self._rows_all_layers([slot]).reshape(-1)
        self.observed.pop(slot, None)
        if self.converted.pop(slot, None) is not None:
            store = self._rows_all_layers([self.member_of[slot].slot]).reshape(-1)
            free_lanes(self.pool, *self._flat(), rows, store, gate_only=self.rule.gate_only)
        else:
            free_rows(self.pool, *self._flat(), rows)
        self.live.discard(slot)
        self.ledger.freed()
        ck = self.forking.pop(slot, None)
        if ck is not None:  # claimed, never forked: the claim back
            ck.claims -= 1
            ck.budget += 1
            self._settle(ck)
        ck = self.member_of.pop(slot, None)
        if ck is not None:
            ck.members.discard(slot)
            self.group_of[slot: slot + 1].fill_(-1)
            self._settle(ck)

    def clear(self):
        """Every token slot and list page back to the pool, every row empty, no checkpoint
        (released: the host side only, `reinit` restores the device on resume)."""
        if not self.paused:
            self.pool.clear()
            self.tables.fill_(self.pool.sink)
            self.lengths.zero_()
            self.heads.zero_()
            self.group_of.fill_(-1)
        self.live.clear()
        self.observed.clear()
        self.converted.clear()
        self.free_holders += list(self.checkpoints)
        for table in (self.checkpoints, self.index, self.want, self.made, self.forking, self.member_of):
            table.clear()
        self.pending.clear()
        self.ledger.freed()

    # ---------------------------------------------------------------- prompt sharing

    def _plan_checkpoint(self, rid, prefix: int, count: int):
        """A wanted checkpoint inside this chunk: its place in the chunk and a holder,
        when a request slot and the list entries of a copy (worst case) are free."""
        want = self.want.get(rid) if rid is not None else None
        if want is None:
            return None
        cut = want[0] - 1  # SGLang matches a prompt at most up to its last token
        if not prefix <= cut < prefix + count:
            return None
        del self.want[rid]
        need = cut * self.unit
        if cut < 1 or not self.free_holders or not self._room(0, need):
            self.stats["skipped"] += 1
            return None
        self.ledger.charge(0, need)
        self.made_count += 1
        ck = Checkpoint(self.free_holders.pop(), cut, want[1], self.made_count)
        self.checkpoints[ck.slot] = ck
        return cut - prefix, ck, rid

    def _take_checkpoint(self, layer: int, rows: torch.Tensor, ck: Checkpoint, rid):
        """The request's memory, as it stands in this layer, forked into the checkpoint's
        rows (read once: its store's bucket starts taken, while it holds its slots)."""
        table, lengths, heads, dst = self.tables[layer], self.lengths[layer], self.heads[layer], self.rows(ck.slot)
        fork_rows(self.pool, table, lengths, heads, rows, dst)
        if self.read_once:
            self.starts[layer, dst - self.store_base] = store_starts(self.pool, table, lengths, heads, dst,
                                                                     self._fill(ck.length), self.rule.window)
        if layer == self.tables.size(0) - 1:
            ck.entries = int(self.lengths[:, dst].sum())
            self.made[rid] = ck
            self.stats["checkpoints"] += 1

    def _room(self, slots: int, entries: int) -> bool:
        if not self.ledger.fits(slots, entries) and not self.ledger.exact:
            self.refresh()
        return self.ledger.fits(slots, entries)

    def register(self, ck: Checkpoint, key: bytes):
        """A made checkpoint becomes matchable under `key`."""
        if ck.holding and ck.slot in self.checkpoints:
            ck.key = key
            self.index[(ck.length, key)] = ck

    def match(self, tokens, limit: int, salt: str | None = None) -> Checkpoint | None:
        """The longest registered checkpoint with budget left whose prompt starts `tokens` within `limit`."""
        best = None
        for (length, key), ck in self.index.items():
            if length <= limit and ck.budget > 0 and (best is None or length > best.length) \
                    and key == prompt_key(tokens, length, salt):
                best = ck
        return best

    def claim(self, slot: int, ck: Checkpoint):
        """The request slot will fork the checkpoint when its first extend begins."""
        assert slot not in self.live and ck.holding, (slot, ck.slot)
        self.forking[slot] = ck
        ck.budget -= 1
        ck.claims += 1

    def _fork_in(self, slot: int, prefix: int):
        ck = self.forking.pop(slot)
        assert ck.length == prefix and ck.holding, (slot, prefix, ck.length, ck.holding)
        self.fork(ck.slot, [slot])
        ck.claims -= 1
        ck.members.add(slot)
        self.member_of[slot] = ck
        self.group_of[slot: slot + 1].fill_(ck.slot)
        self.stats["forks"] += 1
        self._settle(ck)

    def _settle(self, ck: Checkpoint):
        """Release a spent checkpoint (no budget, no claim pending); retire a released
        one whose group has left."""
        if ck.holding and ck.budget <= 0 and ck.claims <= 0:
            self.release(ck)
        elif not ck.holding and not ck.members and ck.slot in self.checkpoints:
            drop_lists(self.pool, *self._flat(), self._rows_all_layers([ck.slot]).reshape(-1))
            self._retire(ck)

    def release(self, ck: Checkpoint, evicted: bool = False):
        """The checkpoint can no longer be forked: its rows drop their holds, so a slot
        returns once no request holds it; its lists stay as the group's store while
        read-once members live."""
        if not ck.holding:
            return
        ck.holding = False
        self.index.pop((ck.length, ck.key), None)
        rows = self._rows_all_layers([ck.slot]).reshape(-1)
        if self.read_once and ck.members:
            release_holds(self.pool, *self._flat(), rows)
        else:
            free_rows(self.pool, *self._flat(), rows)
            self._retire(ck)
        self.ledger.freed()
        self.stats["evicted" if evicted else "released"] += 1

    def _retire(self, ck: Checkpoint):
        self.checkpoints.pop(ck.slot, None)
        self.free_holders.append(ck.slot)
        for rid in [rid for rid, made in self.made.items() if made is ck]:
            del self.made[rid]

    def forget(self, rid):
        """A request left: its wanted checkpoint is not made, a made one never registered goes."""
        self.want.pop(rid, None)
        ck = self.made.pop(rid, None)
        if ck is not None and ck.key is None:
            self.release(ck)

    def evict(self, enough=lambda: False) -> int:
        """Release unlocked checkpoints with no fork pending, oldest first, until
        `enough()`; the count released."""
        done = 0
        for ck in sorted(self.checkpoints.values(), key=lambda c: c.order):
            if enough():
                break
            if ck.holding and ck.locks <= 0 and ck.claims <= 0:
                self.release(ck, evicted=True)
                done += 1
        return done

    def refresh(self):
        """The ledger from the pool as it stands (one host synchronization), every
        forward begun by then done, a charged one not yet begun kept; fails on a
        pool that ran short. Released, the pool is all free (it was cleared at the release)
        and is not read."""
        if self.paused:
            self.ledger.snapshot(self.pool.num_slots, 0, self.started)
            return
        short, free, used = torch.stack([self.pool.short.long(), self.pool.slots.top, self.lengths.sum().long()]).tolist()
        used += sum(self.converted.values())  # converted RefMem requests' keep bits and R
        self.reads += 1
        if short:
            raise RuntimeError(f"the atom memory pool ran out of slots or list pages; charged since the last read "
                               f"(forward, slots, entries): {self.ledger.pending}")
        self.ledger.snapshot(free, used, self.started)

    def available(self) -> int:
        """Dense tokens the memory takes for sure: U slots and U entries each."""
        return max(min(self.ledger.room()), 0) // self.unit

    def fits(self, tokens: int) -> bool:
        """Whether `tokens` dense tokens fit in the worst case, the ledger read first when inexact."""
        if not self.ledger.exact:
            self.refresh()
        return self.ledger.fits(tokens * self.unit, tokens * self.unit)

    def reserve(self, tokens: int, slots: int = 0, entries: int = 0):
        """Charge a forward growing its requests by `tokens` dense tokens (U slots and
        U entries each), and `slots` and `entries` more (its forks); the ledger is read
        first when the estimate falls short, and a charge the truth cannot take raises
        before the forward is launched."""
        need = tokens * self.unit
        if not self._room(need + slots, need + entries):
            raise RuntimeError(f"the atom memory cannot take a forward of {tokens} dense tokens in the worst case "
                               f"({need + slots} slots, {need + entries} entries; free slots and entry room "
                               f"{self.ledger.room()})")
        self.ledger.charge(need + slots, need + entries)

    def census(self, free_requests=()) -> list[str]:
        """Every accounting invariant recomputed from the rows (reductions over all of
        them, a few host synchronizations): the violations, none when sound. Slots:
        each holder count equals the live queue entries naming the slot plus the
        store entries converted requests hold, and the free stack holds exactly the
        slots none holds, once each. Pages: each held once, by a row's queue (the
        pages its entries cover) or a converted request's state, or free once.
        Entries within the list pages' room, and the ledger's estimate within the
        truth. Requests: a request slot holds memory only while live (or a
        checkpoint's), and no live one is free in SGLang (`free_requests`). Sharing:
        a released checkpoint's store holds no slot and lists entries only while its
        group lives; a group's members are live and hold no more of its prompt's
        slots than the checkpoint listed (one copy; private forks aside)."""
        pool, size, out = self.pool, self.rule.page_size, []
        tables, lengths, heads = self._flat()
        n, cols = tables.shape
        lengths, heads = lengths.long(), heads.long()
        holds = torch.ones(n, dtype=torch.bool, device=tables.device)  # rows whose entries hold slots
        for ck in self.checkpoints.values():
            if not ck.holding:
                holds[self._rows_all_layers([ck.slot]).reshape(-1)] = False
        store = self._stores()
        first = state_columns(pool, lengths, store, self.rule.gate_only)
        held = lane_columns(pool, tables, lengths, heads, torch.arange(n, device=tables.device), store,
                            gate_only=self.rule.gate_only)
        if bool(pool.short):
            out.append("short: a take found its stack empty")
        free_pages = pool.pages.stack[: max(int(pool.pages.top), 0)].long()
        pages = torch.bincount(torch.cat([tables[held].long(), free_pages]), minlength=pool.num_pages + 1)
        if not bool((pages[: pool.num_pages] == 1).all()):
            out.append("pages: a list page is lost, or counted twice between the rows and the free stack")
        if int(pages[pool.sink]) or bool((tables[~held] != pool.sink).any()):
            out.append("pages: a row names the sink page within its pages, or a page past them")
        # each held queue page's live entries: those whose offset from the row's head is below its length
        row, col = (held & ~(torch.arange(cols, device=tables.device)[None, :] < first[:, None])).nonzero(as_tuple=True)
        span = cols - first[row]
        rel = torch.remainder(col - first[row] - heads[row] // size, span) * size - heads[row] % size
        at = rel[:, None] + torch.arange(size, device=tables.device)[None, :]
        valid = (at >= 0) & (at < lengths[row][:, None]) & holds[row][:, None]
        listed = pool.lists[tables[row, col].long()][valid].long()
        if self.converted:
            lanes = (store >= 0).nonzero().flatten()
            slot, _, _, kept = held_store(pool, tables, lengths, heads, lanes, store[lanes], gate_only=self.rule.gate_only)
            listed = torch.cat([listed, slot[kept].long()])
        holders = torch.bincount(listed, minlength=pool.num_slots + 1)
        if int(holders[pool.num_slots]):
            out.append("slots: a live entry names the sink slot")
        holders = holders[: pool.num_slots]
        if not torch.equal(holders.to(pool.holders.dtype), pool.holders[: pool.num_slots]):
            out.append("slots: a holder count differs from the live entries naming the slot")
        free = torch.bincount(pool.slots.stack[: max(int(pool.slots.top), 0)].long(), minlength=pool.num_slots + 1)
        if int(free[pool.num_slots]) or not torch.equal(free[: pool.num_slots], (holders == 0).long()):
            out.append("slots: the free stack is not exactly the slots no entry holds, once each")
        used = int(lengths.sum()) + sum(self.converted.values())
        if used > self.ledger.entries:
            out.append(f"entries: {used} live, beyond the list pages' room {self.ledger.entries}")
        est_free, est_room = self.ledger.room()
        if est_free > max(int(pool.slots.top), 0) or est_room > self.ledger.entries - used:
            out.append(f"ledger: estimate {(est_free, est_room)} above the truth "
                       f"{(int(pool.slots.top), self.ledger.entries - used)}")
        holding = self.lengths.view(self.tables.size(0), -1, self.kv_heads).sum((0, 2)).nonzero().flatten().tolist()
        owners = self.live | set(self.checkpoints)
        if set(holding) - owners:
            out.append(f"requests: slots {sorted(set(holding) - owners)} hold memory but are not live")
        if self.live & set(free_requests):
            out.append(f"requests: live slots {sorted(self.live & set(free_requests))} are free in SGLang")
        out += self._share_census()
        return out

    def _share_census(self) -> list[str]:
        out = []
        for ck in self.checkpoints.values():
            if not ck.members <= self.live or any(self.member_of.get(m) is not ck for m in ck.members):
                out.append(f"share: checkpoint {ck.slot} lists members {sorted(ck.members)} that are not its live requests")
            if not ck.holding and not ck.members:
                out.append(f"share: checkpoint {ck.slot} is released with no group but still listed")
            if ck.members and not self.private_forks:
                prompt = set()
                for m in ck.members:
                    slots, pos, _, live = self._memory(m)
                    prompt |= set(slots[live & (pos < ck.length)].tolist())
                if len(prompt) > ck.entries:
                    out.append(f"share: checkpoint {ck.slot}'s group holds {len(prompt)} prompt slots, more than "
                               f"its {ck.entries} entries (a copy)")
        groups = self.group_of.tolist()
        for slot, g in enumerate(groups):
            if (g >= 0) != (slot in self.member_of) or (g >= 0 and self.member_of[slot].slot != g):
                out.append(f"share: request slot {slot} is in group {g} on the device, not on the host")
        if set(self.converted) - set(self.member_of):
            out.append(f"share: converted slots {sorted(set(self.converted) - set(self.member_of))} are in no group")
        return out

    def _memory(self, slot: int) -> tuple:
        """The request slot's whole memory per (layer, KV head) row: slot ids, positions, R
        and the live entries [layers * kv_heads, width] (a converted request's store
        entries with its queue's)."""
        rows = self._rows_all_layers([slot]).reshape(-1)
        (slots, r, pos, live), _, _ = lane_entries(self.pool, *self._flat(), rows, self._stores()[rows],
                                                   gate_only=self.rule.gate_only)
        return slots.long(), pos.long(), r, live

    def _stores(self) -> torch.Tensor:
        """[layers * rows] each row's store row in the flattened tables (converted requests), else -1."""
        store = torch.full((self.lengths.numel(),), -1, dtype=torch.long, device=self.lengths.device)
        for slot in self.converted:
            store[self._rows_all_layers([slot]).reshape(-1)] = self._rows_all_layers([self.member_of[slot].slot]).reshape(-1)
        return store

    def used_pages(self) -> int:
        """List pages the rows hold: each queue's pages and each converted request's state pages."""
        tables, lengths, heads = self._flat()
        return int(lane_columns(self.pool, tables, lengths, heads, torch.arange(tables.size(0), device=tables.device),
                                self._stores(), gate_only=self.rule.gate_only).sum())

    def used_slots(self) -> int:
        return self.pool.num_slots - self.pool.free_slots()

    def positions(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The request slot's memory: lengths [layers, kv_heads] and the original
        positions it holds [layers, kv_heads, longest] in ascending order, -1 past
        each row's length."""
        _, pos, _, live = self._memory(slot)
        pos = torch.where(live, pos, 2**31 - 1).sort(dim=1).values
        lengths = live.sum(1)
        width = max(int(lengths.max()), 1)
        pos = torch.where(torch.arange(width, device=pos.device)[None, :] < lengths[:, None], pos[:, :width], -1)
        layers = self.tables.size(0)
        return lengths.view(layers, self.kv_heads).to(torch.int32), pos.view(layers, self.kv_heads, width).to(torch.int32)
