# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode (atom.engine.fused) against the multi-window cache's step and
the engine's reference step: every memory bit for bit through its rows (lengths,
heads, and per entry in queue order its token's K, V, position, key logit and
R), the list pages and slots accounted for, the free counts equal; across two
layers on one pool, model sizes, subnormal scores under float atomics, rows whose
lanes fill, inactive lanes, slots held by several rows and dropped by several in
one step, and the key logit finished from the gate's projection. The attention
against fp64, the RMSNorm bit for bit against the op-by-op one, and torch's CUDA
summation order as the kernels reproduce it.

Each test body runs on the CPU with the kernels' torch emulations and, with the
same arguments, on CUDA with the Triton kernels (ids ending in -gpu)."""

import copy

import pytest
import torch

from atom.engine import PagePool, fork_rows
from atom.engine import fused
from atom.engine.decode import decode_step, table_cols
from atom.engine.state import LOG_HALF
from test_engine_decode import SCORE, Layer, _atomic_scatter_add, _ftz, assert_pages_accounted, queue

GPU = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a GPU")]
DEVICES = [pytest.param("cpu", id="cpu"), pytest.param("cuda", id="gpu", marks=GPU)]
# the CPU emulation of a chunked prefill (the GPU case stays in the default run)
SLOW_ON_CPU = [pytest.param("cpu", id="cpu", marks=pytest.mark.slow), pytest.param("cuda", id="gpu", marks=GPU)]
HEAD_DIM = 128  # the kernels' float order is torch's for rows of 128


def fused_step(bufs, settle=True):
    """The fused step behind decode_step's signature (one KV head per lane)."""
    def step(pool, table, lengths, heads, rows, positions, new_k, new_v, new_key_bias, feature, *, active=None, **kwargs):
        logit = new_key_bias if new_key_bias is not None else torch.zeros(rows.numel(), device=new_k.device)
        fused.decode_step(pool, table, lengths, heads, rows, positions, new_k[:, None], new_v[:, None], logit[:, None],
                          None if feature is None else feature[:, None], bufs, active=active, settle=settle, **kwargs)
    return step


def _bufs(device, max_context, window, rows=64):
    return fused.Buffers(rows, max_context // window + 1, 4, HEAD_DIM, device)


def _flush(device, monkeypatch):
    """On the CPU, scatter_add_ as CUDA's float atomics compute it (the GPU has them)."""
    if device == "cpu":
        monkeypatch.setattr(torch.Tensor, "scatter_add_", _atomic_scatter_add(torch.Tensor.scatter_add_))


SIZES = {"small": (4, 8, 6, 150, 1024, 1), "model": (256, 512, 8, 1100, 8192, 100)}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", list(SIZES))
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (False, False), (True, False)])
def test_fused_step_matches_the_cache(device, size, gate_only, key_gate):
    """Two layers on one pool, each step against the cache's step: equal lengths and
    memories, every page and slot accounted for."""
    page, window, rows, steps, max_context, every = SIZES[size]
    g = torch.Generator().manual_seed(0)
    pool = PagePool(4000, page, HEAD_DIM, torch.bfloat16, device, key_bias=key_gate and not gate_only)
    step = fused_step(_bufs(device, max_context, window))
    layers = [Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, gate_only, key_gate, device=device,
                    engine_step=step) for _ in range(2)]
    evicted = 0
    for t in range(steps):
        for layer in layers:
            before = int(layer.lengths.sum())
            layer.step(g, pool, t, HEAD_DIM, max_context)
            evicted += before + rows - int(layer.lengths.sum())
        if t % every == 0 or t == steps - 1:
            for layer in layers:
                layer.assert_same(pool)
            assert_pages_accounted(pool, layers)
    assert evicted > steps


@pytest.mark.parametrize("device", DEVICES)
def test_fused_step_matches_the_cache_on_subnormal_scores(device, monkeypatch):
    """Keep logits near 95 make most scores' log-sigmoid subnormal, and a share of the
    memory's R is subnormal: under float atomics (CUDA's, emulated on the CPU) R stays
    the cache's on every scored entry, but the cache's list entry 0 (its padded lanes' zero adds flush it)."""
    _flush(device, monkeypatch)
    g = torch.Generator().manual_seed(4)
    page, window, rows, steps, max_context = 4, 8, 6, 120, 1024
    pool = PagePool(4000, page, HEAD_DIM, torch.bfloat16, device, key_bias=True)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, False, True, device=device,
                  engine_step=fused_step(_bufs(device, max_context, window)), subnormal_share=0.3)
    subnormal = 0
    for t in range(steps):
        layer.step(g, pool, t, HEAD_DIM, max_context, dict(SCORE, initial_alpha_bias=95.0))
        r = layer.log_retention
        subnormal = max(subnormal, int(((r != 0) & (_ftz(r) == 0)).sum()))
        layer.assert_same(pool, flushed_first=True)
        assert_pages_accounted(pool, [layer])
    assert subnormal > 0, "no subnormal R survived in the cache: the test would be vacuous"


@pytest.mark.parametrize("device", DEVICES)
def test_fused_step_matches_the_cache_when_deciding_fills_the_lanes(device, monkeypatch):
    """Near the end of the context a row holds a kept token at every window multiple,
    so the step scores as many entries as it has lanes (every R in memory subnormal)."""
    _flush(device, monkeypatch)
    g = torch.Generator().manual_seed(3)
    page, window, rows, max_context = 1, 4, 6, 61
    pool = PagePool(4000, page, HEAD_DIM, torch.bfloat16, device, key_bias=True)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, 60, max_context, False, True, device=device,
                  engine_step=fused_step(_bufs(device, max_context, window)), subnormal_share=1.0)
    full = 0
    for t in range(max_context - int(layer.starts.max())):
        layer.step(g, pool, t, HEAD_DIM, max_context, dict(SCORE, initial_alpha_bias=95.0))
        age = (layer.starts + t)[:, None] - layer.orig_pos
        live = torch.arange(layer.orig_pos.size(1), device=device)[None, :] < layer.cache_seq_lengths[:, None]
        full += int(((live & (age % window == 0)).sum(1) == max_context // window + 1).sum())
        layer.assert_same(pool, flushed_first=True)
    assert full > 0, "no step filled the lanes: the test would be vacuous"


def _rows_bits(pool, table, lengths, heads, rows) -> list:
    """Per row: its length and, in queue order, each entry's token (K, V, position, key logit, holders) and R, as bits."""
    out = []
    for row in rows.tolist():
        page, off, slot = queue(pool, table, lengths, heads, row)
        out.append([int(lengths[row]), pool.k[slot].view(torch.int16), pool.v[slot].view(torch.int16), pool.pos[slot],
                    pool.holders[slot], pool.r[page, off].view(torch.int32),
                    None if pool.bias is None else pool.bias[slot].view(torch.int32)])
    return out


def _assert_same_rows(a, b, where):
    for i, (x, y) in enumerate(zip(a, b)):
        for j, (u, v) in enumerate(zip(x, y)):
            assert (u is None and v is None) or (u == v if isinstance(u, int) else torch.equal(u, v)), (where, i, j)


def _assert_same_pools(mine, ref, rows, where):
    """The rows of two (pool, table, lengths, heads) bit for bit and the free counts equal
    (which free ids a take hands out may differ: the accounting checks hold each pool's
    free ids unlisted)."""
    _assert_same_rows(_rows_bits(*mine, rows), _rows_bits(*ref, rows), where)
    assert int(mine[0].slots.top) == int(ref[0].slots.top) and int(mine[0].pages.top) == int(ref[0].pages.top), where
    assert not bool(mine[0].short) and not bool(ref[0].short), "a pool ran short: its memories are not valid"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (True, False)])
def test_inactive_lanes_leave_the_memory_as_it_was(device, gate_only, key_gate):
    """Inactive lanes, interleaved and repeating, on rows that hold memory: every step
    equals the reference step over the active lanes alone, every row (the inactive
    ones untouched) bit for bit."""
    g = torch.Generator().manual_seed(4)
    page, window, rows, steps, max_context = 4, 8, 6, 120, 1024
    pool = PagePool(400, page, HEAD_DIM, torch.bfloat16, device, key_bias=key_gate and not gate_only)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, gate_only, key_gate, device=device)
    real, idle = layer.table_rows[:4], layer.table_rows[4:]
    twin = copy.deepcopy((pool, layer.table, layer.lengths, layer.heads))
    mine = (pool, layer.table, layer.lengths, layer.heads)
    lanes = torch.cat([idle[:1], real[:2], idle, idle[:1], real[2:]])
    active = (lanes[:, None] == real[None, :]).any(1)
    kwargs = dict(window=window, max_context_length=max_context, gate_only=gate_only, **SCORE)
    step = fused_step(_bufs(device, max_context, window))
    start = {int(r): int(layer.starts[b]) for b, r in enumerate(layer.table_rows.tolist())}
    evicted = 0
    for t in range(steps):
        n = lanes.numel()
        positions = torch.tensor([start[int(r)] + t for r in lanes.tolist()], dtype=torch.int32, device=device)
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        new_k, new_v = rand(n, HEAD_DIM).to(torch.bfloat16), rand(n, HEAD_DIM).to(torch.bfloat16)
        feature = None if gate_only else (rand(n, HEAD_DIM) / 4).to(torch.bfloat16)
        bias = rand(n) * (2 if gate_only else 0.5)
        bias = bias if (key_gate or gate_only) else None
        before = int(twin[2].sum())
        step(*mine, lanes, positions, new_k, new_v, bias, feature, active=active, **kwargs)
        decode_step(*twin, real, positions[active], new_k[active], new_v[active],
                    None if bias is None else bias[active], None if feature is None else feature[active], **kwargs)
        evicted += before + 4 - int(twin[2].sum())
        _assert_same_pools(mine, twin, layer.table_rows, t)
        assert_pages_accounted(pool, [layer])
    assert evicted > steps // 2, "the run exercised evictions"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (True, False)])
def test_slots_several_rows_hold_and_drop_in_one_step(device, gate_only, key_gate):
    """Rows forked from one memory hold its slots together; one-shot rows evict them
    alike, at the same step: each slot returns once its last holder drops it, the
    holder counts and free sets as the reference step leaves them."""
    g = torch.Generator().manual_seed(6)
    page, window, rows, steps, max_context = 4, 8, 4, 80, 1024
    pool = PagePool(1500, page, HEAD_DIM, torch.bfloat16, device, key_bias=key_gate and not gate_only)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, gate_only, key_gate, device=device)
    src = layer.table_rows.repeat(3)
    dst = torch.arange(rows + 3, rows + 3 + src.numel(), device=device)
    table = pool.new_table(int(dst.max()) + 1, layer.table.size(1))
    table[: layer.table.size(0)] = layer.table
    lengths, heads = (torch.zeros(table.size(0), dtype=torch.int32, device=device) for _ in range(2))
    lengths[: layer.lengths.numel()], heads[: layer.heads.numel()] = layer.lengths, layer.heads
    fork_rows(pool, table, lengths, heads, src, dst)
    every = torch.cat([layer.table_rows, dst])
    starts = layer.starts.repeat(4)
    mine = (pool, table, lengths, heads)
    twin = copy.deepcopy(mine)
    kwargs = dict(window=window, max_context_length=max_context, gate_only=gate_only, **SCORE)
    step = fused_step(_bufs(device, max_context, window))
    shared_drops = 0
    for t in range(steps):
        n = every.numel()
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        new_k, new_v = rand(n, HEAD_DIM).to(torch.bfloat16), rand(n, HEAD_DIM).to(torch.bfloat16)
        feature = None if gate_only else (rand(n, HEAD_DIM) / 4).to(torch.bfloat16)
        bias = rand(n) * (2 if gate_only else 0.5)
        held = int((twin[0].holders[: twin[0].num_slots] > 1).sum())
        step(*mine, every, starts + t, new_k, new_v, bias, feature, **kwargs)
        decode_step(*twin, every, starts + t, new_k, new_v, bias, feature, **kwargs)
        shared_drops += held - int((twin[0].holders[: twin[0].num_slots] > 1).sum())
        _assert_same_pools(mine, twin, every, t)
        assert_pages_accounted(pool, [SimpleLayer(table, lengths, heads)])
    assert shared_drops > 0, "no shared slot was dropped: the test would be vacuous"


class SimpleLayer:
    def __init__(self, table, lengths, heads):
        self.table, self.lengths, self.heads = table, lengths, heads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate_only", [False, True])
def test_fused_step_finishes_the_key_logit_from_the_gate(device, gate_only):
    """Given the gate's projection (bfloat16) and the rule's scale and offset, the key
    logit (and so the memory) as sglang_atom.core.key_logit's tail makes it."""
    g = torch.Generator().manual_seed(7)
    page, window, rows, steps, max_context = 4, 8, 6, 60, 1024
    pool = PagePool(800, page, HEAD_DIM, torch.bfloat16, device, key_bias=not gate_only)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, gate_only, not gate_only, device=device)
    twin = copy.deepcopy((pool, layer.table, layer.lengths, layer.heads))
    mine = (pool, layer.table, layer.lengths, layer.heads)
    gate = (37.5, 5.0)
    kwargs = dict(window=window, max_context_length=max_context, gate_only=gate_only, **SCORE)
    bufs = _bufs(device, max_context, window)
    for t in range(steps):
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        new_k, new_v = rand(rows, HEAD_DIM).to(torch.bfloat16), rand(rows, HEAD_DIM).to(torch.bfloat16)
        feature = None if gate_only else (rand(rows, HEAD_DIM) / 4).to(torch.bfloat16)
        projection = (rand(rows) * 0.1 + 0.13).to(torch.bfloat16)
        positions = layer.starts + t
        fused.decode_step(*mine, layer.table_rows, positions, new_k[:, None], new_v[:, None], projection[:, None],
                          None if feature is None else feature[:, None], bufs, gate=gate, **kwargs)
        key = fused.key_logit_of(projection, gate, gate_only)
        decode_step(*twin, layer.table_rows, positions, new_k, new_v, key, feature, **kwargs)
        _assert_same_pools(mine, twin, layer.table_rows, t)
        assert_pages_accounted(pool, [layer])


@pytest.mark.parametrize("gate_only", [False, True])
def test_the_key_logit_from_the_gate_is_the_models(gate_only):
    """key_logit_of on the gate's projection (what the fused model passes) equals
    sglang_atom.core.key_logit on the residual, bit for bit."""
    from sglang_atom.core import Rule, key_logit

    g = torch.Generator().manual_seed(14)
    rule = Rule(window=512, page_size=256, score_scale=0.05, initial_alpha_bias=2.0, tau=0.1, gate_only=gate_only,
                key_gate=True, alpha_scale=100.0, alpha_offset=5.0, rms_norm_eps=1e-6)
    residual = (torch.randn((9, 256), generator=g) * 3).to(torch.bfloat16)
    norm = (torch.randn(256, generator=g) * 0.1 + 1).to(torch.bfloat16)
    proj = (torch.randn((8, 256), generator=g) * 0.003).to(torch.bfloat16)
    projection = torch.nn.functional.linear(fused.rms_norm(residual, norm, rule.rms_norm_eps), proj)
    mine = fused.key_logit_of(projection, (rule.alpha_scale, rule.alpha_offset), gate_only).t()
    ref = key_logit(residual, norm, proj, None, rule)
    assert mine.dtype == ref.dtype and torch.equal(mine, ref)


@pytest.mark.parametrize("device", DEVICES)
def test_fused_step_decides_at_log_half_as_the_reference(device):
    """R at log 1/2 as float32 rounds it, and one ulp either side, on every entry: the
    fused step evicts exactly where the reference does (a tie keeps the key)."""
    g = torch.Generator().manual_seed(16)
    page, window, rows, max_context = 4, 8, 6, 1024
    pool = PagePool(800, page, HEAD_DIM, torch.bfloat16, device, key_bias=True)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, 2 * window, max_context, False, True, device=device)
    half = torch.tensor(LOG_HALF, dtype=torch.float32)
    near = torch.stack([half, torch.nextafter(half, torch.tensor(-1.0)), torch.nextafter(half, torch.tensor(0.0))])
    pool.r.copy_(near[torch.randint(0, 3, pool.r.shape, generator=g)].to(device))
    twin = copy.deepcopy((pool, layer.table, layer.lengths, layer.heads))
    mine = (pool, layer.table, layer.lengths, layer.heads)
    kwargs = dict(window=window, max_context_length=max_context, **SCORE)
    bufs, before = _bufs(device, max_context, window), int(layer.lengths.sum())
    for t in range(2 * window):
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        new_k, new_v = rand(rows, HEAD_DIM).to(torch.bfloat16), rand(rows, HEAD_DIM).to(torch.bfloat16)
        feature, bias = (rand(rows, HEAD_DIM) / 4).to(torch.bfloat16), rand(rows)
        positions = layer.starts + t
        fused.decode_step(*mine, layer.table_rows, positions, new_k[:, None], new_v[:, None], bias[:, None],
                          feature[:, None], bufs, **kwargs)
        decode_step(*twin, layer.table_rows, positions, new_k, new_v, bias, feature, **kwargs)
        _assert_same_pools(mine, twin, layer.table_rows, t)
    assert before + rows * 2 * window - int(layer.lengths.sum()) > 0, "nothing was evicted"


@pytest.mark.parametrize("device", DEVICES)
def test_one_shot_retention_keeps_subnormals(device):
    """One-shot keep logits near 95 at tau 1: the new tokens' retention (log-sigmoid
    stored as it is) is subnormal, and bit for bit the reference's."""
    g = torch.Generator().manual_seed(15)
    page, window, rows, steps, max_context = 4, 8, 6, 40, 1024
    pool = PagePool(800, page, HEAD_DIM, torch.bfloat16, device, key_bias=False)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, True, False, device=device)
    twin = copy.deepcopy((pool, layer.table, layer.lengths, layer.heads))
    mine = (pool, layer.table, layer.lengths, layer.heads)
    kwargs = dict(window=window, max_context_length=max_context, gate_only=True, **SCORE)
    bufs = _bufs(device, max_context, window)
    subnormal = 0
    for t in range(steps):
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        new_k, new_v = rand(rows, HEAD_DIM).to(torch.bfloat16), rand(rows, HEAD_DIM).to(torch.bfloat16)
        logit = 95 + rand(rows) * 6
        positions = layer.starts + t
        fused.decode_step(*mine, layer.table_rows, positions, new_k[:, None], new_v[:, None], logit[:, None], None,
                          bufs, **kwargs)
        decode_step(*twin, layer.table_rows, positions, new_k, new_v, logit, None, **kwargs)
        _assert_same_pools(mine, twin, layer.table_rows, t)
        r = twin[0].r[: twin[0].num_pages]
        subnormal = max(subnormal, int(((r != 0) & (r.abs() < torch.finfo(torch.float32).tiny)).sum()))
    assert subnormal > 0, "no subnormal retention: the check would be vacuous"


# ---------------------------------------------------------------- the attention


def _exact(q, pool, table, lengths, heads, rows):
    """Each row's attention over its whole queue in fp64 (zeros for an empty row)."""
    out = torch.zeros(q.shape, dtype=torch.float64, device=q.device)
    for i, row in enumerate(rows.tolist()):
        _, _, slot = queue(pool, table, lengths, heads, row)
        if slot.numel():
            k, v = pool.k[slot, 0, 0].double(), pool.v[slot, 0, 0].double()
            out[i] = torch.softmax(q[i].double() @ k.T * HEAD_DIM**-0.5, -1) @ v
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", ["small", "model"])
def test_fused_attention_reads_each_rows_whole_list(device, size):
    """After fused steps (the merge settling the stacks): each row's output against
    fp64 over its whole list, within bfloat16's rounding of the result; empty rows
    read zeros; the pool still accounted for."""
    page, window, rows, steps, max_context, _ = SIZES[size]
    g = torch.Generator().manual_seed(8)
    pool = PagePool(4000, page, HEAD_DIM, torch.bfloat16, device, key_bias=True)
    bufs = _bufs(device, max_context, window)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, steps, max_context, False, True, device=device,
                  engine_step=fused_step(bufs, settle=False))
    lanes = torch.cat([layer.table_rows, torch.nonzero(layer.lengths == 0).flatten()[:2]])
    worst = 0.0
    for t in range(0, min(steps, 300)):
        layer.step(g, pool, t, HEAD_DIM, max_context)
        q = (torch.randn((lanes.numel(), 4, HEAD_DIM), generator=g) * 2).to(torch.bfloat16).to(device)
        out = fused.attend(q, pool, layer.table, layer.lengths, layer.heads, lanes, bufs, HEAD_DIM**-0.5, kv_heads=1)
        exact = _exact(q, pool, layer.table, layer.lengths, layer.heads, lanes)
        worst = max(worst, float((out.double() - exact).abs().max()))
        assert bool((out[rows:] == 0).all()), "an empty row reads zeros"
        assert int(bufs.counters.abs().sum()) == 0, "the merge settled the stacks"
    assert_pages_accounted(pool, [layer])
    assert worst < 2e-2, worst


@pytest.mark.parametrize("device", DEVICES)
def test_dense_read_once_reads_each_requests_whole_row(device):
    """Dense read once (SGLang's token rows): two groups sharing prefixes of different
    lengths, a request outside any group and padded lanes; each row's output against
    the torch reference and fp64 over its whole row, prefixes longer than a split's tiles."""
    from atom.engine.share import attend_dense, dense_keys, group_plan

    g = torch.Generator().manual_seed(17)
    kv, gqa, scale = 8, 4, HEAD_DIM**-0.5
    rand = lambda *shape: torch.randn(shape, generator=g).to(torch.bfloat16).to(device)
    prefixes, own = {1: 3000, 2: 3000, 3: 3000, 4: 700, 5: 700}, {1: 5, 2: 300, 3: 1, 4: 90, 5: 2200, 6: 1500}
    width = max(prefixes.values()) + max(own.values()) + 1
    tokens = 3000 + 700 + sum(own.values()) + 1
    k_buffer, v_buffer = rand(tokens, kv, HEAD_DIM), rand(tokens, kv, HEAD_DIM)
    req_to_token = torch.zeros((8, width), dtype=torch.int32, device=device)
    shared = torch.zeros(8, dtype=torch.int32, device=device)
    starts, used = {3000: 1, 700: 3001}, 3701  # token 0 is the padding row's; two prompts stored once each
    seq = {}
    for slot in range(1, 7):
        prefix = prefixes.get(slot, 0)
        assert prefix + own[slot] <= width and used + own[slot] <= tokens, "a row would outgrow its token row"
        if prefix:
            req_to_token[slot, :prefix] = torch.arange(starts[prefix], starts[prefix] + prefix, dtype=torch.int32,
                                                       device=device)
        req_to_token[slot, prefix:prefix + own[slot]] = torch.arange(used, used + own[slot], dtype=torch.int32,
                                                                     device=device)
        shared[slot], seq[slot], used = prefix, prefix + own[slot], used + own[slot]
    lanes = [0, 1, 4, 6, 2, 0, 5, 3]
    slots = torch.tensor(lanes, device=device)
    seq_lens = torch.tensor([seq.get(s, 1) for s in lanes], device=device)
    leader, count, members = group_plan(dense_keys(req_to_token, slots, shared),
                                        torch.zeros(len(lanes) ** 2 + 1, dtype=torch.int32, device=device))
    assert int(leader.sum()) == 2 and int(count.max()) == 3, "two groups: the check would be vacuous"
    bufs = fused.Buffers(len(lanes) * kv, 1, gqa, HEAD_DIM, device)
    q = (rand(len(lanes) * kv, gqa, HEAD_DIM).float() * 4).to(torch.bfloat16)  # peaked: outputs of order 1
    out = fused.attend_dense_once(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared,
                                  (leader.to(torch.int32), count, members), bufs, scale)
    ref = attend_dense(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, scale)
    real = (slots != 0).repeat_interleave(kv)
    exact = torch.zeros(q.shape, dtype=torch.float64, device=device)
    for i in range(q.size(0)):
        lane, h = i // kv, i % kv
        toks = req_to_token[lanes[lane], : int(seq_lens[lane])].long()
        exact[i] = torch.softmax(q[i].double() @ k_buffer[toks, h].double().T * scale, -1) @ v_buffer[toks, h].double()
    assert bool(out.isfinite().all())
    assert float(exact[real].abs().mean()) > 0.2, "flat attention: the check would be loose"
    torch.testing.assert_close(out[real].float(), ref[real].float(), rtol=0, atol=1e-2)
    assert float((out[real].double() - exact[real]).abs().max()) < 1e-2


# ---------------------------------------------------------------- the RMSNorm and torch's float order


@pytest.mark.parametrize("device", DEVICES)
def test_rms_norm_is_the_op_by_op_norm(device):
    """atom.engine.fused.rms_norm bit for bit sglang_atom.core.rms_norm's ops, at batch
    sizes giving each of torch's lane counts and at the 8B's and 4B's widths (on CUDA
    the one-launch norm itself, and its startup check passes)."""
    g = torch.Generator().manual_seed(9)
    for width in (4096, 2560):
        weight = (torch.randn(width, generator=g) * 0.2 + 1).to(torch.bfloat16).to(device)
        for tokens in (1, 2, 3, 4, 7, 8, 15, 16, 17, 64, 300):
            x = (torch.randn((tokens, width), generator=g) * torch.rand((tokens, 1), generator=g) * 30)
            x = x.to(torch.bfloat16).to(device)
            h = x.to(torch.float32)
            ref = weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
            out = fused._rms_norm_launch(x, weight, 1e-6) if device == "cuda" else fused.rms_norm(x, weight, 1e-6)
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (width, tokens)
        assert device != "cuda" or fused.norm_verified(device, width)


def test_norm_lanes_follow_torchs_reduce_plan():
    """One lane per float4 of the row, 512 threads in a block, one warp per row from 16 rows."""
    assert [fused.norm_lanes(t, 4096) for t in (1, 2, 3, 4, 7, 8, 15, 16, 300, 600)] == \
        [512, 256, 256, 128, 128, 64, 64, 32, 32, 32]
    assert fused.norm_lanes(1, 2560) == 512 and fused.norm_lanes(16, 2560) == 32 and fused.norm_lanes(1, 64) is None


def _rows_of_products(g, n, device):
    a = (torch.randn((n, 128), generator=g) * torch.rand((n, 1), generator=g) * 30).to(torch.bfloat16)
    b = (torch.randn((n, 128), generator=g) / 4).to(torch.bfloat16)
    return (a.float() * b.float()).to(device)


def test_the_order_probes_trials_tell_every_two_orders_apart():
    """Every two candidate orders sum some of the probe's rows differently in each group of
    row counts, so the probe can match at most one candidate per group."""
    for group in fused.order_trials():
        sums = [torch.cat([fused.dot_order_emulated(x, order) for x in group]) for order in fused.ORDERS]
        for a in fused.ORDERS:
            for b in fused.ORDERS[a + 1:]:
                assert not torch.equal(sums[a], sums[b]), (a, b)


def test_the_order_probe_refuses_a_tie(monkeypatch):
    """Rows every order sums exactly (small integers): every candidate matches, none is taken."""
    g = torch.Generator().manual_seed(20)
    rows = [torch.randint(-50, 50, (n, 128), generator=g).float() for n in (16, 3)]
    monkeypatch.setattr(fused, "order_trials", lambda: [[rows[0]], [rows[1]]])
    assert fused.sum_orders.__wrapped__("cpu") == (None, None)


@pytest.mark.parametrize("device", DEVICES)
def test_prepare_refuses_where_no_order_is_found(monkeypatch, device):
    """The fused path fails where it is set up (the memory's construction, before any
    capture), not at its first step: on CUDA prepare raises when the probe finds no
    order for either row group; off CUDA nothing is read."""
    monkeypatch.setattr(fused, "sum_orders", lambda d: (3, None))
    with pytest.raises(RuntimeError, match="summation order"):
        fused._orders(device)
    if device == "cuda":
        with pytest.raises(RuntimeError, match="summation order"):
            fused.prepare(0.1, device)
    else:
        fused.prepare(0.1, device)


@pytest.mark.parametrize("device", DEVICES)
def test_the_kernels_find_and_reproduce_torchs_summation_order(device):
    """Every candidate order sums the row (fp64 within fp32 rounding), the kernel's sum in
    each equal to its torch emulation bit for bit, on the probe's rows too; on CUDA the
    probe finds the order this torch sums rows of 128 in (16 rows or more, and fewer) and
    the kernel's sums in it equal torch's at every row count."""
    g = torch.Generator().manual_seed(10)
    x = _rows_of_products(g, 37, device)
    for order in fused.ORDERS:
        mine = fused._dot_rows(x, order)
        torch.testing.assert_close(mine.double(), x.double().sum(-1), rtol=1e-5, atol=1e-3)
        assert torch.equal(mine, fused.dot_order_emulated(x, order)), order
        for trial in (t for group in fused.order_trials() for t in group):
            assert torch.equal(fused._dot_rows(trial.to(device), order).cpu(), fused.dot_order_emulated(trial, order))
    big, small = fused.sum_orders(device)
    if device == "cuda":
        assert big is not None and small is not None, (big, small)
        for rows in (1, 7, 8, 15, 16, 17, 528, 4100):
            for x in (_rows_of_products(g, rows, device), fused.spread_rows(g, rows).to(device)):
                assert torch.equal(fused._dot_rows(x, big if rows >= 16 else small), x.sum(-1)), rows


# ---------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate_only,key_gate", [(False, True), (True, False)])
def test_fused_decode_replays_from_a_cuda_graph(device, gate_only, key_gate):
    """The step and the attention (with its merge) recorded once and replayed against
    the same calls run eagerly on a copy of the memory: outputs and memory bit for
    bit (on the CPU the replay is a second eager run)."""
    g = torch.Generator().manual_seed(11)
    page, window, rows, max_context = 4, 8, 6, 1024
    pool = PagePool(800, page, HEAD_DIM, torch.bfloat16, device, key_bias=key_gate and not gate_only)
    layer = Layer(g, pool, rows, page, window, HEAD_DIM, 40, max_context, gate_only, key_gate, device=device)
    bufs = _bufs(device, max_context, window)
    kwargs = dict(window=window, max_context_length=max_context, gate_only=gate_only, **SCORE)
    rand = lambda *shape: torch.randn(shape, generator=g).to(device)
    static = dict(positions=layer.starts.clone(), k=rand(rows, 1, HEAD_DIM).to(torch.bfloat16),
                  v=rand(rows, 1, HEAD_DIM).to(torch.bfloat16), logit=rand(rows, 1) * 2,
                  feature=(rand(rows, 1, HEAD_DIM) / 4).to(torch.bfloat16), q=rand(rows, 4, HEAD_DIM).to(torch.bfloat16))
    fused.prepare(SCORE["tau"], device)

    def run(p, table, lengths, heads, b):
        fused.decode_step(p, table, lengths, heads, layer.table_rows, static["positions"], static["k"], static["v"],
                          static["logit"], None if gate_only else static["feature"], b, settle=False, **kwargs)
        return fused.attend(static["q"], p, table, lengths, heads, layer.table_rows, b, HEAD_DIM**-0.5, kv_heads=1)

    mine = (pool, layer.table, layer.lengths, layer.heads)
    twin = copy.deepcopy(mine)
    twin_bufs = copy.deepcopy(bufs)
    run(*copy.deepcopy(mine + (bufs,)))  # the kernels compile outside the capture
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(*mine, bufs)
        replay = graph.replay
    else:
        replay, out = (lambda: None), None
    for t in range(30):
        static["positions"].copy_(layer.starts + t)
        for name in ("k", "v", "logit", "feature", "q"):
            static[name].copy_(rand(*static[name].shape).to(static[name].dtype))
        if device == "cuda":
            replay()
            got = out.clone()
        else:
            got = run(*mine, bufs)
        ref = run(*twin, twin_bufs)
        assert torch.equal(got, ref), t
        _assert_same_pools(mine, twin, layer.table_rows, t)


# ---------------------------------------------------------------- prefill


PREFILL_SCORE = dict(window=512, score_scale=0.05, initial_alpha_bias=2.0, tau=0.1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bias", [2.0, 9.5], ids=["scores", "subnormal"])
def test_prefill_kernels_are_the_torch_maths(device, bias):
    """The chunk's decisions and the carry through a chunk, bit for bit the torch
    functions', on chunks shorter than a window, ragged and whole, with the key logit
    strided as the model passes it and a memory carried from any position; with keep
    logits near 9.5 at tau 0.1 most log-sigmoids are subnormal, which torch keeps."""
    from atom.engine.state import advance_multi_window_carried_state, compute_multi_window_inference_state

    g = torch.Generator().manual_seed(12)
    score = dict(PREFILL_SCORE, initial_alpha_bias=bias)
    scorer = dict(window_size=score["window"], score_scale=score["score_scale"],
                  initial_alpha_bias=score["initial_alpha_bias"], tau=score["tau"])
    rand = lambda *shape: torch.randn(shape, generator=g)
    n, died, subnormal = 8, 0, 0
    for chunk in (1, 300, 512, 513, 1500, 2048):
        k = rand(chunk, n, HEAD_DIM).to(torch.bfloat16).to(device).transpose(0, 1)  # [n, C, D], strided
        feature = (rand(n, chunk, HEAD_DIM) / 4).to(torch.bfloat16).to(device)
        key_bias = rand(chunk, n).to(torch.bfloat16).to(device).t()  # [n, C], strided
        death, r = fused.chunk_state(k, feature, key_bias, **score)
        ref_death, ref_r = compute_multi_window_inference_state(key_low_rank=k[None], boundary_low_rank=feature[None],
                                                                key_bias=key_bias[None], **scorer)
        assert torch.equal(death, ref_death) and torch.equal(r.view(torch.int32), ref_r.view(torch.int32)), chunk
        subnormal += int(((ref_r != 0) & (ref_r.abs() < torch.finfo(torch.float32).tiny)).sum())
        tokens, start = 700, 4096 + 37
        carried = rand(n, tokens, HEAD_DIM).to(torch.bfloat16).to(device)
        log_r = (torch.rand((n, tokens), generator=g) * -1.2).to(device)
        pos = torch.randint(0, start, (n, tokens), generator=g).to(torch.int32).to(device)
        carried_bias = rand(n, tokens).to(device)
        death, r = fused.carry_state(carried, feature, log_r, pos, start, chunk, carried_bias, **score)
        ref_death, ref_r = advance_multi_window_carried_state(
            key_features=carried, boundary_low_rank=feature, log_retention=log_r, orig_pos=pos,
            start=torch.full((n,), start, device=device), key_bias=carried_bias, chunk_len=chunk, **scorer)
        assert torch.equal(death, ref_death) and torch.equal(r.view(torch.int32), ref_r.view(torch.int32)), chunk
        died += int((ref_death < 2**31 - 1).sum())
    assert (died if bias == 2.0 else subnormal) > 0, "the check would be vacuous"


def test_the_carry_kernels_order_follows_the_references_slices(monkeypatch):
    """The row count the carry kernel picks its summation order by, per token (its
    slice of carry_slice tokens, as the kernel computes it), equal to the row count of
    each sum the torch function makes over that token's scores, on memories of one
    slice and of several, a last slice of fewer rows than an order's threshold."""
    from atom.engine.state import advance_multi_window_carried_state, carry_slice

    g = torch.Generator().manual_seed(19)
    seen = []
    real_sum = torch.Tensor.sum

    def recording_sum(self, *args, **kwargs):
        if self.dim() == 3 and self.size(-1) == HEAD_DIM:
            seen.append(self.shape[:-1].numel())
        return real_sum(self, *args, **kwargs)

    multi, few = 0, 0
    for n, tokens, chunk in ((1, 305, 300), (8, 700, 1), (64, 4500, 300), (64, 4097, 513), (1, 131077, 1)):
        span = carry_slice(n, HEAD_DIM, chunk)
        tok = torch.arange(tokens)
        rule = n * torch.minimum(torch.tensor(span), tokens - tok // span * span)  # the kernel's `big` operand
        seen.clear()
        monkeypatch.setattr(torch.Tensor, "sum", recording_sum)
        advance_multi_window_carried_state(
            key_features=torch.randn((n, tokens, HEAD_DIM), generator=g).to(torch.bfloat16),
            boundary_low_rank=torch.randn((n, chunk, HEAD_DIM), generator=g).to(torch.bfloat16),
            log_retention=torch.zeros((n, tokens)), orig_pos=torch.randint(0, 4096, (n, tokens), generator=g),
            start=torch.full((n,), 4096), window_size=512, score_scale=0.05, initial_alpha_bias=2.0, tau=0.1)
        monkeypatch.undo()
        crossings = -(-chunk // 512)
        assert len(seen) % crossings == 0, seen
        assert all(len(set(seen[i:i + crossings])) == 1 for i in range(0, len(seen), crossings)), seen
        sums = torch.tensor(seen[::crossings])  # one row count per slice, in token order
        assert int(sums.sum()) == n * tokens, (n, tokens, chunk)
        lengths = (sums // n).repeat_interleave(sums // n)
        assert torch.equal(rule, n * lengths), (n, tokens, chunk)
        multi, few = multi + int(sums.numel() > 1), few + int(int(sums.min()) < 16)
    assert multi > 0 and few > 0, "no slice boundary or no slice under 16 rows: the check would be vacuous"


@pytest.mark.parametrize("device", SLOW_ON_CPU)
@pytest.mark.parametrize("gate_only", [False, True])
def test_fused_prefill_chunks_are_the_reference_chunks(device, gate_only):
    """A prompt prefilled in ragged chunks, some shorter than a window (as a prompt's
    checkpoint splits its prefill), with and without the fused maths: outputs and
    memories bit for bit."""
    from atom.engine import prefill_chunk

    g = torch.Generator().manual_seed(13)
    n, gqa, context = 4, 4, 8192
    pools = [PagePool(400, 256, HEAD_DIM, torch.bfloat16, device, key_bias=not gate_only) for _ in range(2)]
    tables = [p.new_table(n, table_cols(context, PREFILL_SCORE["window"], 256)) for p in pools]
    lengths = [torch.zeros(n, dtype=torch.int32, device=device) for _ in range(2)]
    heads = [torch.zeros(n, dtype=torch.int32, device=device) for _ in range(2)]
    rows = torch.arange(n, device=device)
    start = 0
    for chunk in (700, 1, 300, 1024, 1300, 513):
        assert start + chunk <= context, "a row would outgrow its table"
        rand = lambda *shape: torch.randn(shape, generator=g).to(device)
        q = rand(n, gqa, chunk, HEAD_DIM).to(torch.bfloat16)
        k, v = rand(n, chunk, HEAD_DIM).to(torch.bfloat16), rand(n, chunk, HEAD_DIM).to(torch.bfloat16)
        feature = None if gate_only else (rand(n, chunk, HEAD_DIM) / 4).to(torch.bfloat16)
        key_bias = (rand(n, chunk) * 2).float() if gate_only else rand(n, chunk).to(torch.bfloat16)
        outs = [prefill_chunk(pool, table, length, head, rows, start, q, k, v, feature, key_bias, scale=HEAD_DIM**-0.5,
                              gate_only=gate_only, fused=f, **PREFILL_SCORE)
                for pool, table, length, head, f in zip(pools, tables, lengths, heads, (True, False))]
        assert torch.equal(outs[0], outs[1]), chunk
        _assert_same_pools((pools[0], tables[0], lengths[0], heads[0]), (pools[1], tables[1], lengths[1], heads[1]), rows,
                           chunk)
        assert_pages_accounted(pools[0], [SimpleLayer(tables[0], lengths[0], heads[0])])
        start += chunk
    assert int(lengths[0].sum()) < n * start, "nothing was evicted: the check would be vacuous"
