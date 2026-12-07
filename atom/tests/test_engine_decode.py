# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's decode step against the multi-window cache's `_decode_step`
(eager), step by step from the same prefilled memories: equal lengths and
bitwise equal memories (each token's K, V, position and key logit through its
slot, its R in its entry), compared by position (the engine's rows are queues in
bucket order, the cache's lists in its compaction order), with two layers sharing
one pool, batch rows mapped to scattered table rows, and the pool's list pages
and slots accounted for after every step; each queue in bucket order; the
compiled step likewise, one graph for every batch size, never eager, never
compiling inside a capture, never copying a whole pool tensor. Under CUDA's float
atomics (emulated), R equals the cache's but where the cache's padded lanes add
zero to its list entry 0 and flush a subnormal R there (the queue has no such
entry; no decision can tell)."""

import functools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo

from atom.cache_multi_window import LOG_HALF, _decode_step
from atom.cache_multi_window import gate_only_log_retention as cache_gate_only
from atom.engine import PagePool, append_rows, decode_step, gate_only_log_retention
from atom.engine.decode import held_columns, locate, table_cols

reference_step = _decode_step._torchdynamo_orig_callable
SCORE = {"score_scale": 0.3, "initial_alpha_bias": 0.5, "tau": 1.0}
compiled_step = functools.partial(decode_step, compiled=True)


@pytest.fixture(autouse=True)
def fresh_dynamo():
    """Each test compiles its own shapes, never against an earlier test's recompile count."""
    torch._dynamo.reset()
    yield


def queue(pool, table, lengths, heads, row: int, first: int = 0):
    """Row `row`'s queue in order: its entries' pages, offsets and slots."""
    s = torch.arange(int(lengths[row]), device=table.device)
    first = torch.tensor([first], device=table.device)
    page, off = locate(table[row: row + 1].long(), heads[row: row + 1].long(), s[None, :], pool.page_size, first)
    page, off = page[0], off[0]
    return page, off, pool.lists[page, off].long()


def by_position(pool, table, lengths, heads, row: int, first: int = 0) -> dict:
    """Row `row`'s memory sorted by position: position, K, V, key logit, holders and R (floats as bits)."""
    page, off, slot = queue(pool, table, lengths, heads, row, first)
    order = pool.pos[slot].argsort()
    page, off, slot = page[order], off[order], slot[order]
    out = dict(pos=pool.pos[slot], k=pool.k[slot, 0, 0].view(torch.int16), v=pool.v[slot, 0, 0].view(torch.int16),
               holders=pool.holders[slot], r=pool.r[page, off].view(torch.int32))
    if pool.bias is not None:
        out["bias"] = pool.bias[slot].view(torch.int32)
    return out


def assert_bucket_order(pool, table, lengths, heads, row: int, next_pos: int, window: int, first: int = 0):
    """The queue lists its entries by (position - next position) mod window, then position."""
    _, _, slot = queue(pool, table, lengths, heads, row, first)
    pos = pool.pos[slot].long()
    key = torch.remainder(pos - next_pos, window) * (1 << 32) + pos
    assert bool((key[1:] > key[:-1]).all()), "the queue is not in bucket order"


class Layer:
    """One layer's prefilled memory in both layouts: the dense-metadata cache
    `_decode_step` runs on, and the same rows appended into the shared pool."""

    def __init__(self, g, pool, rows, page, window, head_dim, steps, max_context, gate_only, key_gate,
                 device="cpu", engine_step=decode_step, subnormal_share=0.0):
        self.rows, self.window, self.gate_only, self.key_gate = rows, window, gate_only, key_gate
        self.engine_step = engine_step
        self.starts = torch.randint(window, 6 * window, (rows,), generator=g, dtype=torch.int32)
        counts = [int(torch.randint(0, int(s) + 1, (), generator=g)) for s in self.starts]
        width = max(max(counts), 1)
        pos = torch.zeros((rows, width), dtype=torch.int32)
        for b, c in enumerate(counts):
            pos[b, :c] = torch.randperm(int(self.starts[b]), generator=g)[:c].sort().values
        age = self.starts[:, None] - pos
        if gate_only:  # past its first crossing a kept key's decision kept it
            r = gate_only_log_retention(torch.randn((rows, width), generator=g) * 2, 1.0)
            r = torch.where(age > window, torch.rand((rows, width), generator=g) * -LOG_HALF + LOG_HALF, r)
        else:  # a pending decision may already sit below log 1/2
            r = torch.rand((rows, width), generator=g) * -1.5
        if subnormal_share:  # a prefill can leave R subnormal (its sums do not flush)
            tiny = torch.finfo(torch.float32).tiny
            r = torch.where(torch.rand((rows, width), generator=g) < subnormal_share,
                            -torch.rand((rows, width), generator=g) * tiny, r)
        bias = torch.randn((rows, width), generator=g) * 0.5
        k = torch.randn((rows, width, head_dim), generator=g).to(torch.bfloat16)
        v = torch.randn((rows, width, head_dim), generator=g).to(torch.bfloat16)
        counts = torch.tensor(counts, dtype=torch.int32)

        # the dense-metadata cache: every column of every row allocated, shuffled pages
        cols = (width + steps) // page + 2
        self.cap = cols * page
        self.block_table = torch.randperm(rows * cols, generator=g).to(torch.int32).view(rows, cols)
        self.key_blocks = torch.zeros((rows * cols, page, 1, head_dim), dtype=torch.bfloat16)
        self.value_blocks = torch.zeros_like(self.key_blocks)
        self.orig_pos = torch.zeros((rows, self.cap), dtype=torch.int32)
        self.log_retention = torch.zeros((rows, self.cap))
        self.key_bias = torch.zeros((rows, self.cap)) if pool.bias is not None else None
        for b, c in enumerate(counts.tolist()):
            s = torch.arange(c)
            blocks, offs = self.block_table[b, s // page].long(), s % page
            self.key_blocks[blocks, offs, 0] = k[b, :c]
            self.value_blocks[blocks, offs, 0] = v[b, :c]
            self.orig_pos[b, :c] = pos[b, :c]
            self.log_retention[b, :c] = r[b, :c]
            if self.key_bias is not None:
                self.key_bias[b, :c] = bias[b, :c]
        self.cache_seq_lengths = counts.clone()

        # the pool: this layer's batch rows scattered over a wider table
        self.table = pool.new_table(rows + 3, table_cols(max_context, window, page))
        self.lengths = torch.zeros(rows + 3, dtype=torch.int32, device=device)
        self.heads = torch.zeros(rows + 3, dtype=torch.int32, device=device)
        self.table_rows = torch.randperm(rows + 3, generator=g)[:rows].to(device)
        append_rows(pool, self.table, self.lengths, self.heads, self.table_rows, k.to(device), v.to(device),
                    pos.to(device), r.to(device), bias.to(device) if pool.bias is not None else None, counts.to(device),
                    self.starts.to(device), window=window)
        self.device = device
        for name in ("starts", "block_table", "key_blocks", "value_blocks", "orig_pos", "log_retention",
                     "key_bias", "cache_seq_lengths"):
            if getattr(self, name) is not None:
                setattr(self, name, getattr(self, name).to(device))
        self.t = 0

    def step(self, g, pool, t, head_dim, max_context, score=SCORE):
        positions = self.starts + t
        new_k = torch.randn((self.rows, head_dim), generator=g).to(torch.bfloat16).to(self.device)
        new_v = torch.randn((self.rows, head_dim), generator=g).to(torch.bfloat16).to(self.device)
        feature = torch.randn((self.rows, head_dim), generator=g).to(torch.bfloat16).to(self.device)
        new_bias = (torch.randn((self.rows,), generator=g) * (2 if self.gate_only else 0.5)).to(self.device)
        new_bias = new_bias if (self.key_gate or self.gate_only) else None
        reference_step(
            positions=positions, new_k=new_k, new_v=new_v, new_blr=None if self.gate_only else feature,
            orig_pos=self.orig_pos, log_retention=self.log_retention, key_bias=self.key_bias,
            new_key_bias=new_bias, key_blocks=self.key_blocks, value_blocks=self.value_blocks,
            block_table=self.block_table, cache_seq_lengths=self.cache_seq_lengths,
            window=self.window, block_size=pool.page_size,
            k_top=min(self.cap, 2 if self.gate_only else max_context // self.window + 1),
            gate_only=self.gate_only, **score,
        )
        self.engine_step(
            pool, self.table, self.lengths, self.heads, self.table_rows, positions, new_k, new_v, new_bias,
            None if self.gate_only else feature, window=self.window, max_context_length=max_context,
            gate_only=self.gate_only, **score,
        )
        self.t = t + 1

    def assert_same(self, pool, flushed_first=False):
        """Each row's memory equal to the cache's row, by position; `flushed_first`: R
        bitwise but at the cache's list entry 0, which equals ours flushed to zero."""
        assert torch.equal(self.lengths[self.table_rows], self.cache_seq_lengths)
        size = pool.page_size
        for b in range(self.rows):
            row = int(self.table_rows[b])
            mine = by_position(pool, self.table, self.lengths, self.heads, row)
            n = int(self.cache_seq_lengths[b])
            s = torch.arange(n, device=self.device)
            order = self.orig_pos[b, :n].argsort()
            old, off = self.block_table[b, s // size].long()[order], (s % size)[order]
            assert torch.equal(mine["pos"], self.orig_pos[b, :n][order])
            assert torch.equal(mine["k"], self.key_blocks[old, off, 0].view(torch.int16))
            assert torch.equal(mine["v"], self.value_blocks[old, off, 0].view(torch.int16))
            if self.key_bias is not None:
                assert torch.equal(mine["bias"], self.key_bias[b, :n][order].view(torch.int32))
            cache_r = self.log_retention[b, :n][order]
            r = mine["r"].view(torch.float32)
            if flushed_first and n:
                first = int((order == 0).nonzero())  # the cache's list entry 0, sorted
                assert torch.equal(_ftz(r[first: first + 1]), cache_r[first: first + 1])
                r, cache_r = torch.cat([r[:first], r[first + 1:]]), torch.cat([cache_r[:first], cache_r[first + 1:]])
            assert torch.equal(r.view(torch.int32), cache_r.view(torch.int32))
            assert_bucket_order(pool, self.table, self.lengths, self.heads, row, int(self.starts[b]) + self.t,
                                self.window)


def assert_pool_accounted(pool, tables, extra_holds=None):
    """Over every (table, lengths, heads) holding the pool's memory: each row holds
    exactly the list pages its queue covers, the rest of its columns the sink, and
    held and free pages partition the pool; each slot's holder count is the number
    of live entries naming it (and `extra_holds` [slots], holds kept outside the
    queues), and the free slots are exactly the slots none holds, each once."""
    size = pool.page_size
    held, listed = [], []
    for table, lengths, heads in tables:
        table, lengths, heads = (t.reshape(-1, table.size(-1)) if t is table else t.reshape(-1)
                                 for t in (table, lengths, heads))
        used = held_columns(heads.long(), lengths.long(), size, table.size(1))
        assert bool((table[~used] == pool.sink).all())
        held.append(table[used])
        width = max(int(lengths.max()), 1)
        entry = torch.arange(width, device=table.device).expand(table.size(0), width)
        page, off = locate(table.long(), heads.long(), entry, size)
        listed.append(pool.lists[page, off][entry < lengths[:, None]])
    pages = torch.cat(held + [pool.pages.stack[: int(pool.pages.top)]]).sort().values
    assert torch.equal(pages.cpu(), torch.arange(pool.num_pages, dtype=torch.int32))
    listed = torch.cat(listed).long().cpu()
    assert bool((listed < pool.num_slots).all()), "a live entry names the sink slot"
    holders = torch.bincount(listed, minlength=pool.num_slots)
    if extra_holds is not None:
        holders = holders + extra_holds.cpu()
    assert torch.equal(pool.holders[: pool.num_slots].long().cpu(), holders), "holder counts"
    free = pool.slots.stack[: int(pool.slots.top)].long().cpu().sort().values
    assert torch.equal(free, (holders == 0).nonzero().flatten()), "free slots != unheld slots"
    assert not bool(pool.short)


def assert_pages_accounted(pool, layers):
    assert_pool_accounted(pool, [(layer.table, layer.lengths, layer.heads) for layer in layers])


STEPS = [decode_step, compiled_step]
STEP_IDS = ["eager", "compiled"]


@pytest.mark.parametrize("engine_step", STEPS, ids=STEP_IDS)
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (False, False), (True, False)])
def test_decode_step_matches_cache(gate_only, key_gate, engine_step):
    g = torch.Generator().manual_seed(0)
    page, window, head_dim, rows, steps, max_context = 4, 8, 16, 6, 150, 1024
    pool = PagePool(400, page, head_dim, torch.bfloat16, "cpu", key_bias=key_gate and not gate_only)
    layers = [Layer(g, pool, rows, page, window, head_dim, steps, max_context, gate_only, key_gate,
                    engine_step=engine_step) for _ in range(2)]
    assert_pages_accounted(pool, layers)
    evicted = 0
    for t in range(steps):
        for layer in layers:
            before = int(layer.lengths.sum())
            layer.step(g, pool, t, head_dim, max_context)
            evicted += before + rows - int(layer.lengths.sum())
            layer.assert_same(pool)
        assert_pages_accounted(pool, layers)
    assert evicted > steps  # the run exercised evictions and page returns


@pytest.mark.parametrize("engine_step", STEPS, ids=STEP_IDS)
def test_decode_step_matches_cache_at_model_sizes(engine_step):
    """Pages of 256 tokens, window 512, head_dim 128, across two crossings."""
    g = torch.Generator().manual_seed(1)
    page, window, head_dim, rows, steps, max_context = 256, 512, 128, 4, 1100, 8192
    pool = PagePool(200, page, head_dim, torch.bfloat16, "cpu", key_bias=True)
    layer = Layer(g, pool, rows, page, window, head_dim, steps, max_context, gate_only=False, key_gate=True,
                  engine_step=engine_step)
    for t in range(steps):
        layer.step(g, pool, t, head_dim, max_context)
        if t % 100 == 0 or t == steps - 1:
            layer.assert_same(pool)
            assert_pages_accounted(pool, [layer])


@pytest.mark.parametrize("num_slots,first,short_of", [(None, 12, "pages"), (6, 6, "slots")])
def test_take_reports_a_short_stack(num_slots, first, short_of):
    pool = PagePool(3, 4, 8, torch.float32, "cpu", key_bias=False, num_slots=num_slots)
    table, lengths, heads = pool.new_table(2, 8), torch.zeros(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)
    tokens = torch.zeros((1, 16, 8))
    pos = torch.arange(16)[None, :]
    append_rows(pool, table, lengths, heads, torch.tensor([1]), tokens, tokens, pos, torch.zeros((1, 16)), None,
                torch.tensor([first]), torch.tensor([16]), window=4)
    assert not bool(pool.short) and int(pool.slots.top) == 0
    assert int(pool.pages.top) == (0 if short_of == "pages" else 1)
    live = (table.clone(), pool.lists.clone())
    append_rows(pool, table, lengths, heads, torch.tensor([0]), tokens, tokens, pos, torch.zeros((1, 16)), None,
                torch.tensor([1]), torch.tensor([16]), window=4)
    assert bool(pool.short)
    # the unserved lane got the sink, never a live id: row 1's pages and slots are untouched
    assert torch.equal(table[1], live[0][1]) and torch.equal(pool.lists[: pool.num_pages], live[1][: pool.num_pages])
    page = int(table[0, 0])
    if short_of == "pages":
        assert page == pool.sink
    else:
        assert page != pool.sink and int(pool.lists[page, 0]) == pool.slots.sink


def test_hold_and_release_spread_the_masked_lanes_and_leave_the_pool_as_on_the_sink(monkeypatch):
    """hold and release put each masked lane (it adds zero) on a slot of its own lane number:
    no index takes more than its share of them, and the holders and the free stack end
    exactly as with every masked lane on the sink."""

    def run():
        g = torch.Generator().manual_seed(0)
        pool = PagePool(8, 4, 8, torch.float32, "cpu", key_bias=False, num_slots=40)
        taken = pool.slots.take(torch.ones(30, dtype=torch.bool))
        slots = taken[torch.randint(0, 30, (6, 50), generator=g)]  # slots repeat across lanes
        held, part = torch.rand(6, 50, generator=g) < 0.6, torch.rand(6, 50, generator=g) < 0.5
        pool.hold(taken, torch.ones(30, dtype=torch.bool))
        pool.hold(slots, held)
        pool.release(slots, held & part)
        pool.release(taken, torch.arange(30) % 2 == 0)
        pool.release(slots, held & ~part)
        top = int(pool.slots.top)
        return pool, (pool.holders.clone(), top, pool.slots.stack[:top].clone())

    pool, spread = run()
    ids = pool.spread(torch.full((1000,), pool.slots.sink), torch.zeros(1000, dtype=torch.bool))
    assert int(torch.bincount(ids).max()) == -(-1000 // (pool.num_slots + 1))
    monkeypatch.setattr(PagePool, "spread", lambda self, ids, flat: torch.where(flat, ids, self.slots.sink))
    _, sink = run()
    assert spread[1] > 10, "the case frees slots"
    assert torch.equal(spread[0], sink[0]) and spread[1] == sink[1] and torch.equal(spread[2], sink[2])


def test_gate_only_log_retention_matches_cache():
    logits = torch.cat([torch.randn(1000) * 3, torch.zeros(3)])
    assert torch.equal(gate_only_log_retention(logits, 0.7), cache_gate_only(logits, 0.7))


def test_engine_imports_without_transformers():
    root = Path(__file__).resolve().parents[1]
    code = "import sys, atom.engine; assert 'transformers' not in sys.modules"
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=root)


def _ftz(t):
    return torch.where(t.abs() < torch.finfo(torch.float32).tiny, torch.zeros_like(t), t)


def _atomic_scatter_add(original):
    """scatter_add_ on float32 as CUDA's float atomics compute it: subnormal
    operands and results flush to zero, so even adding zero flushes the slot."""
    def scatter_add_(self, dim, index, src):
        if self.dtype != torch.float32:
            return original(self, dim, index, src)
        touched = torch.zeros(self.shape, dtype=torch.bool, device=self.device).scatter_(dim, index, True)
        self.copy_(torch.where(touched, _ftz(self), self))
        original(self, dim, index, _ftz(src))
        self.copy_(torch.where(touched, _ftz(self), self))
        return self
    return scatter_add_


@pytest.mark.parametrize("engine_step", STEPS, ids=STEP_IDS)
def test_decode_step_matches_cache_under_atomic_flush(engine_step, monkeypatch):
    """Under emulated CUDA atomics, with subnormal R in memory and keep logits near
    95 (subnormal log-sigmoids), R stays bitwise the cache's on every scored entry
    (each takes one atomic add in both); the cache's padded lanes add zero to its
    list entry 0 and flush a subnormal R there, which the queue leaves as it is."""
    monkeypatch.setattr(torch.Tensor, "scatter_add_", _atomic_scatter_add(torch.Tensor.scatter_add_))
    g = torch.Generator().manual_seed(4)
    page, window, head_dim, rows, steps, max_context = 4, 8, 16, 6, 120, 1024
    pool = PagePool(4000, page, head_dim, torch.bfloat16, "cpu", key_bias=True)
    layer = Layer(g, pool, rows, page, window, head_dim, steps, max_context, False, True,
                  engine_step=engine_step, subnormal_share=0.3)
    subnormal = 0
    for t in range(steps):
        layer.step(g, pool, t, head_dim, max_context, dict(SCORE, initial_alpha_bias=95.0))
        r = layer.log_retention
        subnormal = max(subnormal, int(((r != 0) & (_ftz(r) == 0)).sum()))
        layer.assert_same(pool, flushed_first=True)
        assert_pages_accounted(pool, [layer])
    assert subnormal > 0, "no subnormal R survived in the cache: the test would be vacuous"
    assert bool((layer.cache_seq_lengths < layer.starts + steps).any()), "nothing was evicted"


@pytest.mark.parametrize("engine_step", STEPS, ids=STEP_IDS)
def test_step_matches_cache_when_deciding_fills_the_lanes(monkeypatch, engine_step):
    """Near the end of the context a row can hold a kept token at every window
    multiple, so the step scores as many entries as it has lanes (every R in
    memory subnormal, under emulated atomics)."""
    monkeypatch.setattr(torch.Tensor, "scatter_add_", _atomic_scatter_add(torch.Tensor.scatter_add_))
    g = torch.Generator().manual_seed(3)
    page, window, head_dim, rows, max_context = 1, 4, 16, 6, 61
    pool = PagePool(4000, page, head_dim, torch.bfloat16, "cpu", key_bias=True)
    layer = Layer(g, pool, rows, page, window, head_dim, 60, max_context, False, True,
                  engine_step=engine_step, subnormal_share=1.0)
    full = 0
    for t in range(max_context - int(layer.starts.max())):
        layer.step(g, pool, t, head_dim, max_context, dict(SCORE, initial_alpha_bias=95.0))
        age = (layer.starts + t)[:, None] - layer.orig_pos
        live = torch.arange(layer.orig_pos.size(1))[None, :] < layer.cache_seq_lengths[:, None]
        full += int(((live & (age % window == 0)).sum(1) == max_context // window + 1).sum())
        layer.assert_same(pool, flushed_first=True)
    assert full > 0, "no step filled the lanes: the test would be vacuous"


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (True, False)])
def test_decode_step_matches_cache_gpu(gate_only, key_gate, compiled):
    """The step against the cache's on the GPU: lengths and slot contents bitwise
    equal (compiled: the step's index work one inductor graph, its float maths eager)."""
    _run_gpu_step(gate_only, key_gate, SCORE, compiled=compiled)


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_decode_step_matches_cache_on_subnormal_scores_gpu(compiled):
    """Keep logits near 95 make most new tokens' log-sigmoid subnormal, and a share
    of the memory's R is subnormal: R stays the cache's (CUDA atomics flush such
    values in both), but at the cache's list entry 0 (its padded lanes' zero adds)."""
    assert 0 < -float(torch.nn.functional.logsigmoid(torch.tensor(95.0))) < torch.finfo(torch.float32).tiny
    _run_gpu_step(False, True, dict(SCORE, initial_alpha_bias=95.0), subnormal_share=0.3, compiled=compiled)


def _run_gpu_step(gate_only, key_gate, score, subnormal_share=0.0, compiled=False):
    _gpu()
    g = torch.Generator().manual_seed(3)
    page, window, head_dim, rows, steps, max_context = 256, 512, 128, 8, 1100, 8192
    pool = PagePool(400, page, head_dim, torch.bfloat16, "cuda", key_bias=key_gate and not gate_only)
    layer = Layer(g, pool, rows, page, window, head_dim, steps, max_context, gate_only, key_gate, device="cuda",
                  engine_step=functools.partial(decode_step, compiled=compiled), subnormal_share=subnormal_share)
    for t in range(steps):
        layer.step(g, pool, t, head_dim, max_context, score)
        if t % 100 == 0 or t == steps - 1:
            layer.assert_same(pool, flushed_first=bool(subnormal_share))
            assert_pages_accounted(pool, [layer])


def _pool_bits(pool, table, lengths, heads) -> dict:
    """The pool, table, lengths and heads, floats as their bits, the sink slot and sink page left out."""
    s, p = pool.num_slots, pool.num_pages
    out = dict(k=pool.k[:s].view(torch.int16), v=pool.v[:s].view(torch.int16), pos=pool.pos[:s],
               holders=pool.holders[:s], lists=pool.lists[:p], r=pool.r[:p].view(torch.int32),
               slots=pool.slots.stack[:s], slot_top=pool.slots.top, pages=pool.pages.stack[:p],
               page_top=pool.pages.top, short=pool.short, table=table, lengths=lengths, heads=heads)
    if pool.bias is not None:
        out["bias"] = pool.bias[:s].view(torch.int32)
    return {name: t.clone() for name, t in out.items()}


def _run_inactive_lanes(device, gate_only, key_gate, compiled=False):
    """Inactive lanes, interleaved and repeating, on rows that hold memory but are
    not in the batch: every step equals the step over the active lanes alone, bit
    for bit, the sinks aside. R = -0.0 at those rows' first entries shows a stray
    addition of zero. Compiled, both steps are (one graph serves both batch sizes)."""
    import copy

    g = torch.Generator().manual_seed(4)
    page, window, head_dim, rows, steps, max_context = 4, 8, 16, 6, 120, 1024
    pool = PagePool(400, page, head_dim, torch.bfloat16, device, key_bias=key_gate and not gate_only)
    layer = Layer(g, pool, rows, page, window, head_dim, steps, max_context, gate_only, key_gate, device=device)
    real, idle = layer.table_rows[:4], layer.table_rows[4:]
    for row in idle.tolist():
        if int(layer.lengths[row]):
            page_, off, _ = queue(pool, layer.table, layer.lengths, layer.heads, row)
            pool.r[page_[0], off[0]] = -0.0
    twin, twin_table, twin_lengths, twin_heads = copy.deepcopy((pool, layer.table, layer.lengths, layer.heads))
    lanes = torch.cat([idle[:1], real[:2], idle, idle[:1], real[2:]])
    active = (lanes[:, None] == real[None, :]).any(1)
    step = functools.partial(decode_step, window=window, max_context_length=max_context, gate_only=gate_only,
                             compiled=compiled, **SCORE)
    evicted = 0
    for t in range(steps):
        n = lanes.numel()
        # inactive lanes at their rows' own positions, where entries fall due
        start = {int(r): int(layer.starts[b]) for b, r in enumerate(layer.table_rows.tolist())}
        positions = torch.tensor([start[int(r)] + t for r in lanes.tolist()], dtype=torch.int32, device=device)
        new_k = torch.randn((n, head_dim), generator=g).to(torch.bfloat16).to(device)
        new_v = torch.randn((n, head_dim), generator=g).to(torch.bfloat16).to(device)
        feature = None if gate_only else torch.randn((n, head_dim), generator=g).to(torch.bfloat16).to(device)
        bias = (torch.randn((n,), generator=g) * (2 if gate_only else 0.5)).to(device)
        bias = bias if (key_gate or gate_only) else None
        before = int(twin_lengths.sum())
        step(pool, layer.table, layer.lengths, layer.heads, lanes, positions, new_k, new_v, bias, feature,
             active=active)
        step(twin, twin_table, twin_lengths, twin_heads, real, positions[active], new_k[active], new_v[active],
             None if bias is None else bias[active], None if feature is None else feature[active])
        evicted += before + 4 - int(twin_lengths.sum())
        mine = _pool_bits(pool, layer.table, layer.lengths, layer.heads)
        ref = _pool_bits(twin, twin_table, twin_lengths, twin_heads)
        for name in ref:
            assert torch.equal(mine[name], ref[name]), (t, name)
    assert evicted > steps // 2, "the run exercised evictions"


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (False, False), (True, False)])
def test_inactive_lanes_leave_the_memory_as_it_was(gate_only, key_gate, compiled):
    _run_inactive_lanes("cpu", gate_only, key_gate, compiled)


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (True, False)])
def test_inactive_lanes_leave_the_memory_as_it_was_gpu(gate_only, key_gate, compiled):
    """As the CPU test, with CUDA's float atomics."""
    _gpu()
    _run_inactive_lanes("cuda", gate_only, key_gate, compiled)


def _check_page_table(device, page, table_of):
    """Each row's slot ids in queue order up to its length, the sink slot at entry 0
    of an empty row, every later column left as it was."""
    from atom.engine.decode import page_table

    g = torch.Generator().manual_seed(5)
    window, head_dim, max_context = 2 * page, 16, 64 * page
    pool = PagePool(4000, page, head_dim, torch.bfloat16, device, key_bias=False)
    layer = Layer(g, pool, 24, page, window, head_dim, 1, max_context, gate_only=False, key_gate=False, device=device)
    for t in range(3 * window):  # heads off the first column, queues wrapping round their tables
        layer.step(g, pool, t, head_dim, max_context)
    empty = torch.nonzero(layer.lengths == 0).flatten()
    assert empty.numel() > 0 and int(layer.heads.max()) > 0
    rows = torch.cat([layer.table_rows, empty[:1], empty[:1]])
    width = layer.table.size(1) * page
    out = torch.full((rows.numel(), width), -7, dtype=torch.int32, device=device)
    table_of(pool, layer.table, layer.lengths, layer.heads, rows, out)
    lens = layer.lengths[rows].long()
    for i, row in enumerate(rows.tolist()):
        _, _, want = queue(pool, layer.table, layer.lengths, layer.heads, row)
        assert torch.equal(out[i, : len(want)].long(), want)
        rest = out[i, max(len(want), 1):]
        assert bool((rest == -7).all())
        if not len(want):
            assert int(out[i, 0]) == pool.slots.sink
    if table_of is not page_table:
        ref = torch.full_like(out, -7)
        page_table(pool, layer.table, layer.lengths, layer.heads, rows, ref)
        assert torch.equal(out, ref)
    assert int(lens.max()) > 0


def test_page_table_lists_each_row_in_queue_order():
    from atom.engine.decode import page_table

    _check_page_table("cpu", 4, page_table)


@pytest.mark.gpu
@pytest.mark.parametrize("page", [4, 256])
def test_triton_page_table_matches_torch_gpu(page):
    _gpu()
    from atom.engine.triton_scan import page_table_triton

    _check_page_table("cuda", page, page_table_triton)


# ---------------------------------------------------------------- the compiled step


def _layers(g, count, rows=12, gate_only=False, device="cpu", pool=None):
    """Layers with tables of one shape on one pool, at model-like page and window ratios."""
    page, window, head_dim, max_context = 4, 8, 16, 512
    pool = pool or PagePool(3000, page, head_dim, torch.bfloat16, device, key_bias=not gate_only)
    return pool, [Layer(g, pool, rows, page, window, head_dim, 60, max_context, gate_only, not gate_only, device=device)
                  for _ in range(count)]


def _call(step, g, pool, layer, lanes, t, gate_only=False, **kwargs):
    """`step` on the layer's batch rows `lanes` at step t (every other lane inactive)."""
    n, head_dim = lanes.numel(), pool.k.size(-1)
    rand = lambda *shape: torch.randn(shape, generator=g).to(pool.k.device)
    step(pool, layer.table, layer.lengths, layer.heads, layer.table_rows[lanes], layer.starts[lanes] + t,
         rand(n, head_dim).to(torch.bfloat16), rand(n, head_dim).to(torch.bfloat16),
         rand(n) * 2 if gate_only else rand(n), None if gate_only else rand(n, head_dim).to(torch.bfloat16),
         window=layer.window, max_context_length=512, gate_only=gate_only,
         active=torch.arange(n, device=pool.k.device) % 2 == 0, **SCORE, **kwargs)


@pytest.mark.parametrize("gate_only", [False, True])
def test_compiled_step_is_one_graph_for_every_batch_size_and_layer(gate_only):
    """Three layers' tables on one pool, batches of 2 to 12 lanes: one graph,
    compiled at the first call, and every step bitwise the eager step's."""
    import copy

    from atom.engine.decode import compiled_graphs

    g = torch.Generator().manual_seed(6)
    pool, layers = _layers(g, 3, gate_only=gate_only)
    twin, twin_layers = copy.deepcopy((pool, layers))
    for t, n in enumerate([2, 5, 12, 3, 8, 12, 7]):
        lanes = torch.randperm(12, generator=g)[:n]
        for layer, other in zip(layers, twin_layers):
            seed = int(torch.randint(0, 2**31, (), generator=g))
            _call(compiled_step, torch.Generator().manual_seed(seed), pool, layer, lanes, t, gate_only)
            _call(decode_step, torch.Generator().manual_seed(seed), twin, other, lanes, t, gate_only)
            mine = _pool_bits(pool, layer.table, layer.lengths, layer.heads)
            ref = _pool_bits(twin, other.table, other.lengths, other.heads)
            assert all(torch.equal(mine[k], ref[k]) for k in ref), (t, [k for k in ref if not torch.equal(mine[k], ref[k])])
    assert compiled_graphs() == 1


def _run_at_log_half(device):
    """R at log 1/2 as float32 rounds it, and one ulp either side, on every entry:
    the compiled step evicts exactly where the eager one does (a tie keeps the key),
    bitwise, through each entry's first crossing."""
    import copy

    g = torch.Generator().manual_seed(11)
    pool, layers = _layers(g, 1, device=device)
    half = torch.tensor(LOG_HALF, dtype=torch.float32)
    near = torch.stack([half, torch.nextafter(half, torch.tensor(-1.0)), torch.nextafter(half, torch.tensor(0.0))])
    pool.r.copy_(near[torch.randint(0, 3, pool.r.shape, generator=g)].to(device))
    twin, twin_layers = copy.deepcopy((pool, layers))
    lanes, before = torch.arange(12), int(layers[0].lengths.sum())
    for t in range(2 * layers[0].window):
        seed = int(torch.randint(0, 2**31, (), generator=g))
        _call(compiled_step, torch.Generator().manual_seed(seed), pool, layers[0], lanes, t)
        _call(decode_step, torch.Generator().manual_seed(seed), twin, twin_layers[0], lanes, t)
        mine = _pool_bits(pool, layers[0].table, layers[0].lengths, layers[0].heads)
        ref = _pool_bits(twin, twin_layers[0].table, twin_layers[0].lengths, twin_layers[0].heads)
        assert all(torch.equal(mine[k], ref[k]) for k in ref), t
    assert before + 6 * 2 * layers[0].window - int(layers[0].lengths.sum()) > 0, "nothing was evicted"


def test_compiled_step_decides_at_log_half_as_the_eager_step():
    _run_at_log_half("cpu")


@pytest.mark.gpu
def test_compiled_step_decides_at_log_half_as_the_eager_step_gpu():
    _gpu()
    _run_at_log_half("cuda")


def test_compiled_step_never_runs_eagerly():
    """Where dynamo would run the body as plain Python (a dispatch mode on the stack,
    compiling turned off) the compiled step raises."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Passthrough(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    g = torch.Generator().manual_seed(7)
    pool, (layer,) = _layers(g, 1)
    lanes = torch.arange(6)
    _call(compiled_step, g, pool, layer, lanes, 0)
    with Passthrough(), pytest.raises(RuntimeError, match="ran eagerly"):
        _call(compiled_step, g, pool, layer, lanes, 1)
    with torch.compiler.set_stance("force_eager"), pytest.raises(RuntimeError, match="ran eagerly"):
        _call(compiled_step, g, pool, layer, lanes, 1)


def test_compiled_step_fails_at_the_recompile_limit():
    """With dynamo's errors suppressed (as SGLang's attention backends set them) a
    recompile past the limit raises instead of running eagerly."""
    g = torch.Generator().manual_seed(8)
    pool, (wide,) = _layers(g, 1, rows=12)
    _, (narrow,) = _layers(g, 1, rows=5, pool=pool)  # another table shape
    with torch._dynamo.config.patch(recompile_limit=1, suppress_errors=True):
        _call(compiled_step, g, pool, wide, torch.arange(6), 0)
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            _call(compiled_step, g, pool, narrow, torch.arange(4), 0)


def test_compiled_step_does_not_compile_inside_a_capture(monkeypatch):
    """Inside a CUDA graph capture (stood in for on the CPU) a call that would
    compile raises; compiled before the capture, the call runs."""
    import atom.engine.decode as decode

    g = torch.Generator().manual_seed(9)
    pool, (layer,) = _layers(g, 1)
    monkeypatch.setattr(decode, "_capturing", lambda t: True)
    with pytest.raises(Exception, match="fail_on_recompile"):
        _call(compiled_step, g, pool, layer, torch.arange(6), 0)
    monkeypatch.setattr(decode, "_capturing", lambda t: False)
    _call(compiled_step, g, pool, layer, torch.arange(6), 0)  # the warm-up compiles
    monkeypatch.setattr(decode, "_capturing", lambda t: True)
    _call(compiled_step, g, pool, layer, torch.arange(9), 1)  # another batch size, no compile


def _assert_no_pool_pass(device, gate_only):
    """Compiled, the step reads and writes the pool's tensors at the lanes' entries
    alone: no loop and no buffer in the generated code has a pool tensor's size
    (prime sizes, matched by nothing else), as a functional scatter would (it copies
    its whole target)."""
    from torch._inductor.utils import run_and_get_code

    g = torch.Generator().manual_seed(10)
    pool = PagePool(1009, 4, 16, torch.bfloat16, device, key_bias=not gate_only, num_slots=16381)
    _, (layer,) = _layers(g, 1, gate_only=gate_only, device=device, pool=pool)
    _, codes = run_and_get_code(lambda: _call(compiled_step, g, pool, layer, torch.arange(10), 0, gate_only))
    found = pool_sized(codes, pool)
    assert not found, found


def pool_sized(codes, pool: PagePool) -> list:
    """The sizes of a pool tensor (pool sizes prime, matched by nothing else) among the
    loops and buffers of generated code."""
    assert codes, "nothing was compiled"
    pages, slots, page, head_dim = pool.num_pages, pool.num_slots, pool.page_size, pool.k.size(-1)
    sizes = {pages, pages + 1, (pages + 1) * page, slots, slots + 1, (slots + 1) * head_dim}
    pattern = r"x\d+<static_cast<int64_t>\((\d+)LL\)|\b\w*numel = (\d+)\b|empty_strided_\w+\(\((\d+),"
    found = [int(a or b or c) for code in codes for a, b, c in re.findall(pattern, code)]
    assert found, "the pattern matched no loop or buffer: the scan would be vacuous"
    return sorted(set(found) & sizes)


@pytest.mark.parametrize("gate_only", [False, True])
def test_compiled_step_never_copies_a_pool_tensor(gate_only):
    _assert_no_pool_pass("cpu", gate_only)


@pytest.mark.gpu
@pytest.mark.parametrize("gate_only", [False, True])
def test_compiled_step_never_copies_a_pool_tensor_gpu(gate_only):
    _gpu()
    _assert_no_pool_pass("cuda", gate_only)
