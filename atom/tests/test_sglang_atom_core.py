# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SGLang plugin's core (sglang_atom.core.Memory) on fake batch metadata with
SGLang's field names, against the engine called directly per request on its own
pool: requests prefilled in chunks of any length, several per extend batch,
decoded together, joining and leaving across steps, slots reused. Memory
(lengths, positions, K, V, R, key logit) and prefill outputs bitwise, decode
outputs to fp32 rounding; every list page and token slot accounted for after
every step; all back when every request has left. A prompt prefilled once and
forked into several requests stores its K/V once, and each request decodes as
its own private copy would."""

import re
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _pop_mode_temporarily

from atom.engine import PagePool, prefill_chunk
from atom.engine.decode import decode_step, page_table, table_cols
from sglang_atom.core import Memory, Rule, paged_attention
from test_engine_decode import assert_pool_accounted, queue
from utils import ignore_flex_attention_warnings

LAYERS, KV_HEADS, GQA, HEAD_DIM, WINDOW, PAGE, CONTEXT = 2, 2, 2, 16, 8, 4, 128
ARMS = [(False, True), (True, False), (False, False)]  # (gate_only, key gate)


def _rule(gate_only, key_gate):
    return Rule(window=WINDOW, page_size=PAGE, score_scale=0.5, initial_alpha_bias=0.5, tau=1.0, gate_only=gate_only,
                key_gate=gate_only or key_gate, alpha_scale=1.0, alpha_offset=0.0, rms_norm_eps=1e-6)


class Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_idle(self):
        return False

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode

    def is_mixed(self):
        return False


def extend_batch(slots, prefixes, counts):
    """ForwardBatch's extend fields as SGLang fills them."""
    starts = torch.tensor([0] + counts[:-1]).cumsum(0)
    return SimpleNamespace(
        forward_mode=Mode(False), req_pool_indices=torch.tensor(slots), req_pool_indices_cpu=torch.tensor(slots),
        extend_prefix_lens_cpu=list(prefixes), extend_seq_lens_cpu=list(counts), extend_start_loc=starts,
        seq_lens=torch.tensor(prefixes) + torch.tensor(counts),
        positions=torch.cat([torch.arange(p, p + c) for p, c in zip(prefixes, counts)]))


def decode_batch(slots, positions):
    return SimpleNamespace(forward_mode=Mode(True), req_pool_indices=torch.tensor(slots), req_pool_indices_cpu=None,
                           positions=torch.tensor(positions), seq_lens=torch.tensor(positions) + 1)


class Request:
    """One request's tokens (per layer: q, k, v, decision feature, key logit) and the
    engine run directly on its own pool, the reference."""

    def __init__(self, g, length, rule):
        self.rule = rule
        heads = KV_HEADS * GQA
        self.q = torch.randn((LAYERS, length, heads * HEAD_DIM), generator=g)
        self.k = torch.randn((LAYERS, length, KV_HEADS, HEAD_DIM), generator=g)
        self.v = torch.randn((LAYERS, length, KV_HEADS, HEAD_DIM), generator=g)
        self.feature = None if rule.gate_only else torch.randn((LAYERS, KV_HEADS, length, HEAD_DIM), generator=g) / 4
        scale = 2.0 if rule.gate_only else 0.5
        self.key_bias = torch.randn((LAYERS, KV_HEADS, length), generator=g) * scale if rule.key_gate else None
        self.pool = PagePool(256, PAGE, HEAD_DIM, torch.float32, "cpu", key_bias=rule.key_gate and not rule.gate_only)
        self.tables = [self.pool.new_table(KV_HEADS, table_cols(CONTEXT, WINDOW, PAGE)) for _ in range(LAYERS)]
        self.lengths = [torch.zeros(KV_HEADS, dtype=torch.int32) for _ in range(LAYERS)]
        self.heads = [torch.zeros(KV_HEADS, dtype=torch.int32) for _ in range(LAYERS)]
        self.done = 0  # tokens through the model

    def share_prompt(self, other, prompt):
        """The first `prompt` tokens of `other`, the rest this request's own."""
        for name, axis in (("q", 1), ("k", 1), ("v", 1), ("feature", 2), ("key_bias", 2)):
            if getattr(self, name) is not None:
                getattr(self, name).narrow(axis, 0, prompt).copy_(getattr(other, name).narrow(axis, 0, prompt))

    def inputs(self, layer, lo, hi):
        return (self.q[layer, lo:hi], self.k[layer, lo:hi], self.v[layer, lo:hi],
                None if self.feature is None else self.feature[layer][:, lo:hi],
                None if self.key_bias is None else self.key_bias[layer][:, lo:hi])

    def reference_extend(self, layer, lo, hi):
        q, k, v, feature, key_bias = self.inputs(layer, lo, hi)
        out = prefill_chunk(self.pool, self.tables[layer], self.lengths[layer], self.heads[layer], torch.arange(KV_HEADS), lo,
                            q.view(hi - lo, KV_HEADS, GQA, HEAD_DIM).permute(1, 2, 0, 3), k.transpose(0, 1),
                            v.transpose(0, 1), feature, key_bias, scale=HEAD_DIM**-0.5, **self.rule.engine_kwargs())
        return out.permute(2, 0, 1, 3).reshape(hi - lo, -1)

    def reference_decode(self, layer, pos):
        q, k, v, feature, key_bias = self.inputs(layer, pos, pos + 1)
        rows = torch.arange(KV_HEADS)
        decode_step(self.pool, self.tables[layer], self.lengths[layer], self.heads[layer], rows,
                    torch.full((KV_HEADS,), pos, dtype=torch.int32), k[0], v[0],
                    None if key_bias is None else key_bias[:, 0], None if feature is None else feature[:, 0],
                    max_context_length=CONTEXT, **self.rule.engine_kwargs())
        table = torch.zeros((KV_HEADS, self.tables[layer].size(1) * PAGE), dtype=torch.int32)
        page_table(self.pool, self.tables[layer], self.lengths[layer], self.heads[layer], rows, table)
        out = paged_attention(q.view(KV_HEADS, 1, GQA, HEAD_DIM), self.pool.k, self.pool.v,
                              cache_seqlens=self.lengths[layer], page_table=table, softmax_scale=HEAD_DIM**-0.5)
        return out.reshape(1, -1)

    def memory(self, layer):
        """Per KV head: (positions, R, K, V, key logit) of its memory, in queue order."""
        return row_memory(self.pool, self.tables[layer], self.lengths[layer], self.heads[layer], range(KV_HEADS))


def row_memory(pool, table, lengths, heads, rows):
    """Per row: (positions, R, K, V, key logit) of its memory, in queue order."""
    out = []
    for row in rows:
        page, off, slot = queue(pool, table, lengths, heads, row)
        out.append((pool.pos[slot], pool.r[page, off], pool.k[slot, 0, 0], pool.v[slot, 0, 0],
                    None if pool.bias is None else pool.bias[slot]))
    return out


def core_memory(mem, slot, layer):
    return row_memory(mem.pool, mem.tables[layer], mem.lengths[layer], mem.heads[layer], mem.rows(slot).tolist())


def assert_pages_accounted(mem):
    if not mem.converted:
        assert_pool_accounted(mem.pool, [(mem.tables, mem.lengths, mem.heads)])
    assert mem.used_pages() + mem.pool.free_pages() == mem.pool.num_pages, "free + used list pages != total"
    held = (mem.pool.holders[: mem.pool.num_slots] > 0).sum()
    assert mem.used_slots() == int(held) and int(held) + mem.pool.free_slots() == mem.pool.num_slots
    mem.refresh()  # these runs charge nothing
    assert mem.census() == [], mem.census()


def assert_all_back(mem):
    assert mem.used_pages() == 0 and mem.pool.free_pages() == mem.pool.num_pages
    assert mem.used_slots() == 0 and int(mem.pool.holders.sum()) == 0 and not mem.live
    assert_pages_accounted(mem)


def assert_same_memory(mem, slot, request):
    for layer in range(LAYERS):
        assert torch.equal(mem.lengths[layer, mem.rows(slot)], request.lengths[layer])
        for core_head, ref_head in zip(core_memory(mem, slot, layer), request.memory(layer)):
            for a, b in zip(core_head, ref_head):
                assert (a is None and b is None) or torch.equal(a, b)


def run_extend(mem, batch_requests, out_check=True):
    """One extend batch [(slot, request, count)]: the core on the concatenated
    tokens against each request's direct engine prefill."""
    slots = [slot for slot, _, _ in batch_requests]
    prefixes = [req.done for _, req, _ in batch_requests]
    counts = [count for _, _, count in batch_requests]
    mem.begin(extend_batch(slots, prefixes, counts))
    for layer in range(LAYERS):
        parts = [req.inputs(layer, req.done, req.done + count) for _, req, count in batch_requests]
        cat = lambda i, dim: None if parts[0][i] is None else torch.cat([p[i] for p in parts], dim=dim)
        out = mem.extend(layer, cat(0, 0), cat(1, 0), cat(2, 0), cat(3, 1), cat(4, 1), HEAD_DIM**-0.5)
        ref = torch.cat([req.reference_extend(layer, req.done, req.done + count) for _, req, count in batch_requests])
        assert torch.equal(out, ref)
    for _, req, count in batch_requests:
        req.done += count


def run_decode(mem, batch_requests, pad=0, g=None):
    """One decode step over [(slot, request)], with `pad` padded lanes (request slot
    0, position 0, random inputs, as a CUDA graph pads its batch) at the front and
    in the middle: their outputs finite, the requests' as without them."""
    lanes = list(batch_requests)
    for i in range(pad):
        lanes.insert(0 if i % 2 == 0 else len(lanes) // 2, (0, Request(g, 1, batch_requests[0][1].rule)))
    real = [slot != 0 for slot, _ in lanes]
    slots = [slot for slot, _ in lanes]
    positions = [req.done if slot else 0 for slot, req in lanes]
    mem.begin(decode_batch(slots, positions))
    for layer in range(LAYERS):
        parts = [req.inputs(layer, req.done, req.done + 1) for _, req in lanes]
        cat = lambda i, dim: None if parts[0][i] is None else torch.cat([p[i] for p in parts], dim=dim)
        k = torch.cat([p[1] for p in parts])  # [B, kv_heads, head_dim]
        out = mem.decode(layer, cat(0, 0), k, cat(2, 0), cat(3, 1), cat(4, 1), HEAD_DIM**-0.5)
        assert bool(out.isfinite().all())
        ref = torch.cat([req.reference_decode(layer, req.done) for _, req in batch_requests])
        torch.testing.assert_close(out[torch.tensor(real)], ref, rtol=1e-6, atol=1e-6)
    for _, req in batch_requests:
        req.done += 1


@ignore_flex_attention_warnings
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("pad", [0, 3], ids=["unpadded", "padded"])
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_core_matches_the_engine_per_request(gate_only, key_gate, pad, compiled):
    """With `pad` padded lanes in every decode batch: they leave the memory exactly
    as it was (every request's memory still bitwise its reference's, slot 0 holds
    nothing, every page and slot accounted for). Compiled, against the eager
    reference: one graph for every batch and layer."""
    import torch._dynamo

    from atom.engine.decode import compiled_graphs

    torch._dynamo.reset()
    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(0)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu", compiled=compiled)
    a, b, c, d = (Request(g, 100, rule) for _ in range(4))
    live = {3: a, 1: b, 5: c}

    def check():
        for slot, req in live.items():
            if req.done:
                assert_same_memory(mem, slot, req)
        assert_pages_accounted(mem)

    run_extend(mem, [(3, a, 13), (1, b, 10)])  # a whole, b's first chunk
    check()
    run_extend(mem, [(1, b, 12), (5, c, 7)])  # b's second chunk (ragged) with c joining
    check()
    for step in range(30):
        run_decode(mem, [(slot, req) for slot, req in live.items() if req is not b or step >= 5], pad, g)
        if step == 4:
            run_extend(mem, [(1, b, 9)])  # b's last chunk, then b decodes
        if step == 12:
            mem.free(3)  # a leaves; d takes its slot
            del live[3]
            check()
            run_extend(mem, [(3, d, 17)])
            live[3] = d
        check()
    held = mem.used_pages()
    for slot in list(live):
        mem.free(slot)
    assert held > 0
    assert_all_back(mem)
    for req in (b, c, d):
        assert int(sum(lengths.sum() for lengths in req.lengths)) < LAYERS * KV_HEADS * req.done, \
            "nothing was evicted: the test would be vacuous"
    assert compiled_graphs() == int(compiled)


class GraphUnsafe(TorchDispatchMode):
    """The ops of a region a CUDA graph cannot record, seen on CPU: a Python number
    written through tensor indices (copied from pageable host memory on CUDA),
    tensors made from host data, and reads that wait for the device. `pause` runs
    the kernels the region calls through (on CUDA: Triton and FA3) and the compiled
    step (one fullgraph graph: no read of the device can trace) outside the mode."""

    SYNC = {"nonzero", "masked_select", "_local_scalar_dense", "is_nonzero", "equal", "bincount",
            "unique_consecutive", "_unique2", "unique_dim", "lift_fresh", "lift_fresh_copy"}

    def __init__(self):
        super().__init__()
        self.found = []

    def pause(self, fn):
        def run(*args, **kwargs):
            with _pop_mode_temporarily():
                return fn(*args, **kwargs)
        return run

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.overloadpacket.__name__
        masks = lambda indices: any(i is not None and i.dtype in (torch.bool, torch.uint8) for i in indices)
        where = next((f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_stack())
                      if "/atom/engine/" in f.filename or "/sglang_atom/" in f.filename), "?")
        if name in ("index_put_", "index_put", "_index_put_impl_") and (args[2].dim() == 0 or masks(args[1])):
            self.found.append(f"{name} of a number or through a mask at {where}")
        elif name == "index" and masks(args[1]):
            self.found.append(f"index through a mask at {where}")
        elif name in self.SYNC or (func is torch.ops.aten.repeat_interleave.Tensor and kwargs.get("output_size") is None):
            self.found.append(f"{name} at {where}")
        return func(*args, **kwargs)


@ignore_flex_attention_warnings
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_decode_records_in_a_cuda_graph(gate_only, key_gate, compiled, monkeypatch):
    """plan_decode and decode, the region the backend records, on padded lanes and
    requests that evict: nothing a CUDA graph cannot capture (compiled: the eager
    rest of the step)."""
    import atom.engine.decode as decode

    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(2)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu", compiled=compiled)
    a, b = Request(g, 60, rule), Request(g, 60, rule)
    run_extend(mem, [(3, a, 20), (1, b, 13)])
    for _ in range(4):
        run_decode(mem, [(3, a), (1, b)], 2, g)
    lanes = [(0, Request(g, 1, rule)), (3, a), (0, Request(g, 1, rule)), (1, b)]
    batch = decode_batch([s for s, _ in lanes], [req.done if s else 0 for s, req in lanes])
    mem.begin_host(batch)  # host side, before each replay
    guard = GraphUnsafe()
    mem.table_of, mem.attend = guard.pause(mem.table_of), guard.pause(mem.attend)
    monkeypatch.setattr(decode, "_compiled", guard.pause(decode._compiled))
    with guard:
        mem.plan_decode(batch.req_pool_indices, batch.positions)
        for layer in range(LAYERS):
            parts = [req.inputs(layer, req.done if s else 0, (req.done if s else 0) + 1) for s, req in lanes]
            cat = lambda i, dim: None if parts[0][i] is None else torch.cat([p[i] for p in parts], dim=dim)
            mem.decode(layer, cat(0, 0), cat(1, 0), cat(2, 0), cat(3, 1), cat(4, 1), HEAD_DIM**-0.5)
    assert guard.found == [], guard.found
    assert int(mem.lengths.sum()) < LAYERS * KV_HEADS * (a.done + b.done + 2), "nothing was evicted: the region would be partly idle"


@ignore_flex_attention_warnings
@ignore_flex_attention_warnings
@pytest.mark.parametrize("fused", [False, True], ids=["current", "fused"])
@pytest.mark.parametrize("share", [0, 4], ids=["private", "shared-read-once"])
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_a_released_memory_is_rebuilt_as_constructed(gate_only, key_gate, share, fused):
    """SGLang's release of the KV cache loses the memory's device contents: while
    released, clearing and reading the ledger touch none of them (every slot reads as
    free), and on resume `reinit` gives every device tensor its constructed value (the
    fused decode's buffers too: its stacks' counters are zero between steps), bitwise a
    fresh memory's, at the same addresses (what CUDA graphs keep reading); requests then
    run on it exactly as on the engine."""
    rule = _rule(gate_only, key_gate)
    kw = dict(num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
              max_context_length=CONTEXT, dtype=torch.float32, device="cpu", share=share, read_once=bool(share), gqa=GQA,
              fused=fused)
    mem, fresh = Memory(rule, **kw), Memory(rule, **kw)
    g = torch.Generator().manual_seed(3)
    a = Request(g, 100, rule)
    run_extend(mem, [(3, a, 21)])
    for _ in range(12):
        run_decode(mem, [(3, a)])
    tensors = [t for t, _ in mem._made]
    assert len(tensors) == len(fresh._made) > 10
    if fused:
        assert all(any(t is u for u in tensors) for t in vars(mem.fused).values() if isinstance(t, torch.Tensor))
    addresses = [t.data_ptr() for t in tensors]
    mem.paused = True  # the release: then the contents are gone
    for t in tensors:
        t.copy_(torch.randint(-(2**30), 2**30, t.shape, generator=g).to(t.dtype) if t.dtype != torch.bool
                else torch.ones_like(t))
    mem.clear()
    mem.refresh()
    assert mem.ledger.room()[0] == mem.pool.num_slots and not mem.live  # not the scribbled stack top
    mem.paused = False
    mem.reinit()
    now = mem._tensors()  # what the memory holds now, every one of them
    assert [t.data_ptr() for t in now] == addresses and len(now) == len(tensors)
    assert all(torch.equal(t, u) for t, (u, _) in zip(now, fresh._made))
    b = Request(g, 100, rule)
    run_extend(mem, [(2, b, 17)])
    for _ in range(12):
        run_decode(mem, [(2, b)])
    assert_same_memory(mem, 2, b)
    assert_pages_accounted(mem)


def test_begin_refuses_lost_or_stale_memory():
    rule = _rule(False, True)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=40, max_requests=2,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match="gone"):
        mem.begin(extend_batch([1], [5], [3]))  # a later chunk on a slot with no memory
    req = Request(torch.Generator().manual_seed(1), 64, rule)
    run_extend(mem, [(1, req, 9)])
    with pytest.raises(RuntimeError, match="held"):
        mem.begin(extend_batch([1], [0], [3]))  # a first chunk on a slot not freed
    mem.free(1)
    mem.begin(extend_batch([1], [0], [3]))
    mem.pool.short.fill_(True)
    mem.begin(decode_batch([1], [3]))  # begin reads nothing from the device: the next read of the ledger fails
    with pytest.raises(RuntimeError, match="ran out"):
        mem.refresh()
    mem.clear()
    assert_all_back(mem)


@ignore_flex_attention_warnings
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_fork_stores_the_prompt_once_and_matches_private_copies(gate_only, key_gate):
    """A prompt prefilled once (two chunks) and forked into four requests, which
    decode with their own tokens, against four private requests that prefill the
    prompt themselves: memories and outputs equal; the fork takes no token slot;
    the slots in use stay the union of the requests' live slots (the prompt's K/V
    once), and once the source has left mid-decode, at most the private copies' total."""
    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(5)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=300, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    prompt, source = 40, Request(g, 100, rule)
    samples = {slot: Request(g, 100, rule) for slot in (2, 3, 4, 5)}
    for req in samples.values():
        req.share_prompt(source, prompt)
    run_extend(mem, [(1, source, 16)])
    run_extend(mem, [(1, source, prompt - 16)])
    for req in samples.values():
        for lo, hi in ((0, 16), (16, prompt)):
            for layer in range(LAYERS):
                req.reference_extend(layer, lo, hi)
        req.done = prompt
    before = mem.used_slots()
    mem.fork(1, list(samples))
    assert mem.used_slots() == before and int(mem.pool.holders.max()) == 1 + len(samples)
    for slot, req in samples.items():
        assert_same_memory(mem, slot, req)
    with pytest.raises(AssertionError):
        mem.fork(1, [2])  # a request that holds memory
    saved = 0
    for step in range(60):
        run_decode(mem, list(samples.items()))
        if step == 20:
            mem.free(1)
        for slot, req in samples.items():
            assert_same_memory(mem, slot, req)
        assert_pages_accounted(mem)
        if step >= 20:
            private = sum(req.pool.num_slots - req.pool.free_slots() for req in samples.values())
            assert mem.used_slots() <= private
            saved = max(saved, private - mem.used_slots())
    assert saved > 0, "no slot stayed shared after the source left: the test would be vacuous"
    for slot in samples:
        mem.free(slot)
    assert_all_back(mem)
    assert int(sum(lengths.sum() for lengths in samples[2].lengths)) < LAYERS * KV_HEADS * samples[2].done, \
        "nothing was evicted: the test would be vacuous"


@pytest.mark.parametrize("gate_only", [False, True])
def test_the_low_water_marks_hold_the_peak_in_use(gate_only):
    """The free stacks' low-water marks: at least what was in use after every extend and
    decode step (the marks also see takes inside a forward), never above the pool, and a
    mark restarts them at the use of the moment."""
    rule = _rule(gate_only, False)
    g = torch.Generator().manual_seed(0)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    pool = mem.pool
    use = lambda: (pool.num_slots - pool.free_slots(), pool.num_pages - pool.free_pages())
    a, b = Request(g, 60, rule), Request(g, 60, rule)
    seen = [use()]
    run_extend(mem, [(3, a, 40), (1, b, 25)])
    seen.append(use())
    for _ in range(20):
        run_decode(mem, [(3, a), (1, b)])
        seen.append(use())
    mem.free(3)
    seen.append(use())
    slots, pages = pool.in_use_peak()
    assert slots >= max(s for s, _ in seen) > 0 and pages >= max(p for _, p in seen) > 0
    assert slots <= pool.num_slots and pages <= pool.num_pages
    pool.mark()
    assert pool.in_use_peak() == use()


def test_the_memory_report_prints_the_round_once(capsys):
    """sglang_atom.plugin.memory_report: the 'atom' memory's slots and pages in use at their
    peak with its block tables, within its region; SGLang's memory at its live tokens; one
    line per round."""
    from sglang_atom.plugin import _round, memory_report

    rule = _rule(False, False)
    g = torch.Generator().manual_seed(0)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    runner = SimpleNamespace(attn_backend=SimpleNamespace(memory=mem))
    _round(runner).update(busy=True, live=300, capacity=1000)
    run_extend(mem, [(3, Request(g, 60, rule), 40)])
    memory_report(runner)
    memory_report(runner)  # the round was printed: nothing more
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("ATOM MEMORY round 1: KV in use peak ")
    slots, pages = mem.pool.in_use_peak()
    slot_bytes, page_bytes = mem.pool.bytes_per()
    fixed = sum(t.numel() * t.element_size() for t in (mem.tables, mem.lengths, mem.heads))
    used = slots * slot_bytes + pages * page_bytes + fixed
    reserved = mem.pool.num_slots * slot_bytes + mem.pool.num_pages * page_bytes + fixed
    assert 0 < slots < mem.pool.num_slots and 0 < pages < mem.pool.num_pages
    assert f"KV in use peak {used / 2 ** 30:.2f} GiB of {reserved / 2 ** 30:.2f} GiB reserved (token slots {slots} of " in lines[0]
    assert "SGLang live tokens peak 300 of 1000" in lines[0]
    config = SimpleNamespace(num_hidden_layers=4, get_num_kv_heads=lambda tp: 2, head_dim=128)
    dense = SimpleNamespace(attn_backend=SimpleNamespace(), model_config=config, kv_cache_dtype=torch.bfloat16)
    _round(dense).update(busy=True, live=2 ** 18, capacity=2 ** 20)
    memory_report(dense)
    line = capsys.readouterr().out.strip()
    # 2^18 tokens x (2 x 4 layers x 2 heads x 128 x 2 bytes) = 1 GiB of the 4 GiB pool
    assert line.startswith("ATOM MEMORY round 1: KV in use peak 1.00 GiB of 4.00 GiB reserved (tokens 262144 of 1048576)")


@ignore_flex_attention_warnings
@pytest.mark.parametrize("sinks", [0, 3])
def test_a_fixed_window_with_sinks_holds_the_first_positions_and_the_last_window(sinks):
    """The SWA baseline on the one-shot path: every key's keep logit says evict, the rule's
    sinks are kept for good; after every prefill chunk and decode step each (layer, head)
    row holds exactly positions 0..sinks-1 and the last WINDOW positions."""
    import dataclasses

    rule = dataclasses.replace(_rule(True, False), sinks=sinks)
    g = torch.Generator().manual_seed(2)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=4,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    heads = KV_HEADS * GQA
    rand = lambda *shape: torch.randn(*shape, generator=g)
    done = 0

    def check():
        _, pos, _, live = mem._memory(2)
        expected = sorted(set(range(min(sinks, done))) | set(range(max(0, done - WINDOW), done)))
        for row in range(pos.size(0)):
            assert sorted(pos[row][live[row]].tolist()) == expected, (done, row)

    for count in (13, 17):  # a prompt in two chunks
        mem.begin(extend_batch([2], [done], [count]))
        for layer in range(LAYERS):
            mem.extend(layer, rand(count, heads * HEAD_DIM), rand(count, KV_HEADS, HEAD_DIM), rand(count, KV_HEADS, HEAD_DIM),
                       None, torch.full((KV_HEADS, count), -5.0), HEAD_DIM**-0.5)
        done += count
        check()
    for _ in range(20):
        mem.begin(decode_batch([2], [done]))
        for layer in range(LAYERS):
            out = mem.decode(layer, rand(1, heads * HEAD_DIM), rand(1, KV_HEADS, HEAD_DIM), rand(1, KV_HEADS, HEAD_DIM),
                             None, torch.full((KV_HEADS, 1), -5.0), HEAD_DIM**-0.5)
            assert bool(out.isfinite().all())
        done += 1
        check()
    mem.free(2)
    assert_all_back(mem)


def test_baseline_sinks_ride_the_one_shot_path_and_reach_the_served_config():
    from sglang_atom import plugin

    config = dict(dms_window_size=8, dms_multi_window_enabled=True, dms_multi_window_gate_only=True,
                  dms_paged_attention_block_size=4, dms_multi_window_score_scale=1.0, dms_multi_window_initial_alpha_bias=0.0,
                  dms_tau=0.1, dms_alpha_scale=100.0, dms_initial_alpha_offset=-1000.0, rms_norm_eps=1e-6)
    assert Rule.from_config(config).sinks == 0
    assert Rule.from_config({**config, "dms_baseline_sinks": 4}).sinks == 4
    with pytest.raises(AssertionError, match="one-shot path"):
        Rule.from_config({**config, "dms_baseline_sinks": 4, "dms_multi_window_gate_only": False,
                          "dms_multi_window_scorer": "qk"})
    kw = plugin.server_args("/m", gate_only=True, max_running_requests=2,
                            model_overrides={"dms_window_size": 3068, "dms_baseline_sinks": 4})
    served = __import__("json").loads(kw["json_model_override_args"])
    assert served["dms_window_size"] == 3068 and served["dms_baseline_sinks"] == 4 and served["dms_multi_window_gate_only"]
    assert "dms_baseline_sinks" not in __import__("json").loads(plugin.server_args("/m", gate_only=True, max_running_requests=2)["json_model_override_args"])
    with pytest.raises(AssertionError, match="the plugin sets"):
        plugin.server_args("/m", gate_only=True, max_running_requests=2, model_overrides={"dms_multi_window_gate_only": False})


def test_snapkv_keeps_every_key_then_compacts_each_prompt_at_its_first_decode_step():
    """The SnapKV baseline on the one-shot path, the gate open: every prompt key kept through
    the prefill; at a request's first decode step each (layer, head) row keeps exactly what
    atom.engine.snapkv chooses from the prompt's last queries (here
    the window spans two chunks, and two requests share each extend), every dropped slot back
    in the pool; each decoded token kept."""
    import dataclasses

    from atom.engine.snapkv import keep_mask, row_budgets, snapkv_scores
    from sglang_atom.core import SINK_KEEP, SNAPKV_KERNEL, SNAPKV_WINDOW

    rule = dataclasses.replace(_rule(True, False), snapkv=0.3, alpha_offset=SINK_KEEP)
    g = torch.Generator().manual_seed(3)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=400, max_requests=4,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    heads, scale = KV_HEADS * GQA, HEAD_DIM**-0.5
    rand = lambda *shape: torch.randn(*shape, generator=g)
    chunks = {1: (50, 20), 2: (30, 15)}
    qs, ks = {s: [[] for _ in range(LAYERS)] for s in chunks}, {s: [[] for _ in range(LAYERS)] for s in chunks}
    for c in range(2):
        counts = [chunks[s][c] for s in chunks]
        mem.begin(extend_batch(list(chunks), [chunks[s][0] if c else 0 for s in chunks], counts))
        for layer in range(LAYERS):
            q, k = rand(sum(counts), heads * HEAD_DIM), rand(sum(counts), KV_HEADS, HEAD_DIM)
            mem.extend(layer, q, k, rand(sum(counts), KV_HEADS, HEAD_DIM), None,
                       torch.full((KV_HEADS, sum(counts)), SINK_KEEP), scale)
            lo = 0
            for slot, n in zip(chunks, counts):
                qs[slot][layer].append(q[lo:lo + n])
                ks[slot][layer].append(k[lo:lo + n])
                lo += n
    for slot in chunks:  # the prefill kept every key
        _, pos, _, live = mem._memory(slot)
        assert all(sorted(pos[row][live[row]].tolist()) == list(range(sum(chunks[slot]))) for row in range(pos.size(0)))
    held = mem.used_slots()
    expected, dropped = {}, 0
    for slot, (a, b) in chunks.items():
        n = a + b
        rows = []
        for layer in range(LAYERS):
            q = torch.cat(qs[slot][layer]).view(n, KV_HEADS, GQA, HEAD_DIM)[-SNAPKV_WINDOW:].transpose(0, 1)
            k = torch.cat(ks[slot][layer]).transpose(0, 1)
            length = torch.full((KV_HEADS,), n)
            votes = snapkv_scores(q, k, length, scale, SNAPKV_KERNEL)
            keep = keep_mask(votes, length, row_budgets(length, None, 0.3, SNAPKV_WINDOW), SNAPKV_WINDOW)
            rows += [sorted(row.nonzero().flatten().tolist()) for row in keep]
            dropped += int((~keep).sum())
        expected[slot] = rows
    done = {s: sum(c) for s, c in chunks.items()}
    for step in range(5):
        mem.host_slots = list(chunks) if step % 2 else None  # the allocator's host slots, else read from the batch
        mem.begin(decode_batch(list(chunks), [done[s] for s in chunks]))
        assert not mem.observed  # compacted once, at the first step
        for layer in range(LAYERS):
            out = mem.decode(layer, rand(2, heads * HEAD_DIM), rand(2, KV_HEADS, HEAD_DIM), rand(2, KV_HEADS, HEAD_DIM),
                             None, torch.full((KV_HEADS, 2), SINK_KEEP), scale)
            assert bool(out.isfinite().all())
        if step == 0:
            assert mem.used_slots() == held - dropped + 2 * LAYERS * KV_HEADS
        for slot in chunks:
            _, pos, _, live = mem._memory(slot)
            for row in range(pos.size(0)):
                decoded = list(range(sum(chunks[slot]), done[slot] + 1))
                assert sorted(pos[row][live[row]].tolist()) == expected[slot][row] + decoded, (slot, row, step)
            done[slot] += 1
    for slot in chunks:
        mem.free(slot)
    assert_all_back(mem)


def test_snapkv_rides_the_one_shot_path_with_the_gate_open():
    from sglang_atom.core import SINK_KEEP

    config = dict(dms_window_size=8, dms_multi_window_enabled=True, dms_multi_window_gate_only=True,
                  dms_paged_attention_block_size=4, dms_multi_window_score_scale=1.0, dms_multi_window_initial_alpha_bias=0.0,
                  dms_tau=0.1, dms_alpha_scale=100.0, dms_initial_alpha_offset=-1000.0, rms_norm_eps=1e-6)
    assert Rule.from_config(config).snapkv == 0
    assert Rule.from_config({**config, "dms_baseline_snapkv": 0.2, "dms_initial_alpha_offset": SINK_KEEP}).snapkv == 0.2
    with pytest.raises(AssertionError, match="gate open"):  # the fixed-policy start's closed gate
        Rule.from_config({**config, "dms_baseline_snapkv": 0.2})


@ignore_flex_attention_warnings
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_decode_reads_count_each_live_request_after_its_step(gate_only, key_gate, capsys):
    """The round's decode reads: after every decode step, each live request's memory (the
    mean over layers and kv heads) and its dense counterpart (its position + 1), padded
    lanes never counted; a reset zeroes them; the memory report prints the totals and
    their ratio."""
    from sglang_atom.plugin import _round, memory_report

    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(1)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu")
    a, b = Request(g, 100, rule), Request(g, 100, rule)
    run_extend(mem, [(3, a, 40), (1, b, 25)])
    assert mem.reads_line() == "" and float(mem.read_steps) == 0  # an extend reads nothing here
    kept = dense = steps = 0.0
    for step in range(25):
        live = [(3, a), (1, b)] if step < 15 else [(1, b)]
        before = {slot: req.done for slot, req in live}
        run_decode(mem, live, pad=2, g=g)
        for slot, _ in live:
            kept += float(mem.lengths[:, mem.rows(slot)].double().mean())
            dense += before[slot] + 1
            steps += 1
    assert float(mem.read_steps) == steps
    torch.testing.assert_close(float(mem.read_kept), kept, rtol=1e-12, atol=0)
    torch.testing.assert_close(float(mem.read_dense), dense, rtol=1e-12, atol=0)
    assert kept < dense, "nothing was evicted: the test would be vacuous"
    runner = SimpleNamespace(attn_backend=SimpleNamespace(memory=mem))
    _round(runner).update(busy=True, live=1, capacity=10)
    memory_report(runner)
    line = capsys.readouterr().out.strip()
    assert f"; decode reads kept {kept:.6f} dense {dense:.6f} over {steps:.0f} request steps (ratio {dense / kept:.4f})" in line
    mem.reset_reads()
    assert float(mem.read_kept) == float(mem.read_dense) == float(mem.read_steps) == 0 and mem.reads_line() == ""


@pytest.mark.parametrize("gate_only,key_gate", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("prefill_chunk,calls", [(None, 3), (1, 5)])
def test_requests_of_one_start_and_length_extend_in_one_call_as_alone(gate_only, key_gate, prefill_chunk, calls,
                                                                      monkeypatch):
    """Consecutive extend pieces of one start and length go through one prefill call, within
    the keys one engine prefill chunk gathers: each request's outputs and memory bitwise its
    own reference's, chunk after chunk, batched or not."""
    import sglang_atom.core as core_module

    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(0)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cpu", prefill_chunk=prefill_chunk)
    counted, prefill = [], core_module.prefill_chunk
    monkeypatch.setattr(core_module, "prefill_chunk", lambda *a, **k: (counted.append(1), prefill(*a, **k))[1])
    a, b, c = (Request(g, 80, rule) for _ in range(3))
    run_extend(mem, [(3, a, 16), (1, b, 16), (5, c, 9)])  # a and b in one call, c alone (uncapped)
    run_extend(mem, [(3, a, 24), (1, b, 24)])  # a later chunk: the carried memories too
    # per layer: 2 + 1 calls batched; capped at a 1-token chunk, 3 + 2 (every piece alone)
    assert len(counted) == calls * LAYERS
    for _ in range(5):
        run_decode(mem, [(3, a), (1, b), (5, c)])
    for slot, req in ((3, a), (1, b), (5, c)):
        assert_same_memory(mem, slot, req)
    assert_pages_accounted(mem)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_extend_forward_returns_the_allocators_cache_gpu(monkeypatch):
    """On CUDA an extend forward returns the caching allocator's free blocks once, after its
    last layer (its eager temporaries grow chunk after chunk)."""
    rule = _rule(False, False)
    g = torch.Generator().manual_seed(0)
    mem = Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=200, max_requests=6,
                 max_context_length=CONTEXT, dtype=torch.float32, device="cuda")
    calls, empty = [], torch.cuda.empty_cache
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: (calls.append(1), empty())[1])
    req = Request(g, 40, rule)
    mem.begin(extend_batch([3], [0], [24]))
    for layer in range(LAYERS):
        inputs = (None if t is None else t.cuda() for t in req.inputs(layer, 0, 24))
        mem.extend(layer, *inputs, HEAD_DIM**-0.5)
        assert len(calls) == (layer == LAYERS - 1)
