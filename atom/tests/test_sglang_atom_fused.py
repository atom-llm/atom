# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plugin's memory (sglang_atom.core.Memory) on the fused decode (atom.engine.fused;
its emulations on the CPU), on the flows of tests/test_sglang_atom_core.py and of prompt
sharing: requests prefilled in chunks and decoded together with
padded lanes, joining and leaving, against the engine per request; a prompt forked
into requests; the prefix cache's sharing flow, shared against private forks and read
once against the current per-row path. Memories bit for bit through their rows,
outputs to fp32 rounding, every page and slot accounted for."""

import pytest
import torch

from sglang_atom.core import Memory, prompt_key
from test_sglang_atom_core import (ARMS, CONTEXT, GQA, HEAD_DIM, KV_HEADS, LAYERS, Request, _rule, assert_all_back,
                                  assert_pages_accounted, assert_same_memory, decode_batch, extend_batch, run_decode, run_extend)
from utils import ignore_flex_attention_warnings

PROMPT, N = 40, 4


def slot_memory(mem, slot) -> list:
    """The request slot's memory per (layer, KV head) row, by position: positions, R
    (bits), K, V and key logits through its slots (a converted request's store entries
    with its queue's)."""
    slots, pos, r, live = mem._memory(slot)
    out = []
    for i in range(slots.size(0)):
        order = pos[i][live[i]].argsort()
        s = slots[i][live[i]][order]
        out.append((pos[i][live[i]][order], r[i][live[i]][order].view(torch.int32), mem.pool.k[s, 0, 0],
                    mem.pool.v[s, 0, 0], None if mem.pool.bias is None else mem.pool.bias[s]))
    return out


def _share_memory(rule, **share):
    return Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=500, max_requests=8,
                  max_context_length=CONTEXT, dtype=torch.float32, device="cpu", gqa=GQA, **share)


def _extend(mem, slot, req, count, rid):
    batch = extend_batch([slot], [req.done], [count])
    batch.rids = [rid]
    mem.begin(batch)
    outs = []
    for layer in range(LAYERS):
        q, k, v, feature, key_bias = req.inputs(layer, req.done, req.done + count)
        outs.append(mem.extend(layer, q, k, v, feature, key_bias, HEAD_DIM**-0.5))
    req.done += count
    return outs


def _decode(mem, lanes, pad_req):
    """One decode step over lanes [(slot, request)], slot 0 a padded lane: the requests' outputs per layer."""
    slots = [slot for slot, _ in lanes]
    positions = [req.done if slot else 0 for slot, req in lanes]
    mem.begin(decode_batch(slots, positions))
    real = torch.tensor([slot != 0 for slot in slots])
    outs = []
    for layer in range(LAYERS):
        parts = [req.inputs(layer, req.done, req.done + 1) if slot else pad_req.inputs(layer, 0, 1) for slot, req in lanes]
        cat = lambda i, dim: None if parts[0][i] is None else torch.cat([p[i] for p in parts], dim=dim)
        out = mem.decode(layer, cat(0, 0), cat(1, 0), cat(2, 0), cat(3, 1), cat(4, 1), HEAD_DIM**-0.5)
        assert bool(out.isfinite().all())
        outs.append(out[real])
    for slot, req in lanes:
        if slot:
            req.done += 1
    return outs


def _group(rule, seed=5):
    """The warm-up (the prompt then its own tokens), n samples sharing the prompt, an outsider."""
    g = torch.Generator().manual_seed(seed)
    warm, outsider = Request(g, 100, rule), Request(g, 100, rule)
    samples = {slot: Request(g, 100, rule) for slot in (2, 3, 4, 5)}
    for req in samples.values():
        req.share_prompt(warm, PROMPT)
    return warm, samples, outsider, Request(g, 1, rule)


def _run(rule, steps=50, seed=5, check=None, **share):
    """The SGLang flow: the warm-up prefills in two chunks (its checkpoint made in the
    second) and leaves; the samples match, claim, fork and extend their last prompt
    token; they decode beside the outsider and two padded lanes. Returns per step the
    outputs, the memories of the samples and the slots in use."""
    mem = _share_memory(rule, share=N, **share)
    warm, samples, outsider, pad = _group(rule, seed)
    tokens = list(range(PROMPT))
    mem.want["w"] = (PROMPT, N)
    _extend(mem, 1, warm, 16, "w")
    assert not mem.checkpoints  # the cut lies in the second chunk
    _extend(mem, 1, warm, PROMPT - 16, "w")
    ck = mem.made.pop("w")
    assert ck.length == PROMPT - 1 and ck.entries == int(mem.lengths[:, mem.rows(ck.slot)].sum()) > 0
    mem.register(ck, prompt_key(tokens, ck.length))
    mem.free(1)
    _extend(mem, 7, outsider, 30, "o")
    before = mem.used_slots()
    for slot, req in samples.items():
        assert mem.match(tokens, PROMPT - 1) is ck and mem.match(tokens, PROMPT - 2) is None
        mem.claim(slot, ck)
        req.done = PROMPT - 1
        _extend(mem, slot, req, 1, f"s{slot}")
    assert not ck.holding and mem.match(tokens, PROMPT - 1) is None  # the budget spent: released
    forked = mem.used_slots() - before
    lanes = [(0, None), (2, samples[2]), (7, outsider), (3, samples[3]), (0, None), (4, samples[4]), (5, samples[5])]
    trace = []
    for step in range(steps):
        outs = _decode(mem, lanes, pad)
        memories = {slot: slot_memory(mem, slot) for slot in samples}
        trace.append((outs, memories, mem.used_slots()))
        mem.refresh()
        assert mem.census() == [], (step, mem.census())
        if check is not None:
            check(mem, step)
    for slot in (2, 3, 4, 5, 7):
        mem.free(slot)
    assert_all_back(mem)
    assert not mem.checkpoints and not mem.member_of and int(mem.group_of.max()) == -1
    return trace, forked, mem


def _same_memory(a, b):
    return all(x is None and y is None or torch.equal(x, y) for ma, mb in zip(a.values(), b.values())
               for ha, hb in zip(ma, mb) for x, y in zip(ha, hb))


def _memory(rule, num_pages, **kwargs):
    return Memory(rule, num_layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, num_pages=num_pages, max_requests=6,
                  max_context_length=CONTEXT, dtype=torch.float32, device="cpu", gqa=GQA, fused=True, **kwargs)


@ignore_flex_attention_warnings
@pytest.mark.parametrize("pad", [0, 3], ids=["unpadded", "padded"])
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_fused_core_matches_the_engine_per_request(gate_only, key_gate, pad):
    """Padded lanes leave the memory as it was; every request's memory stays its
    reference's, every page and slot accounted for, all back at the end."""
    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(0)
    mem = _memory(rule, 200)
    a, b, c, d = (Request(g, 100, rule) for _ in range(4))
    live = {3: a, 1: b, 5: c}

    def check():
        for slot, req in live.items():
            if req.done:
                assert_same_memory(mem, slot, req)
        assert_pages_accounted(mem)

    run_extend(mem, [(3, a, 13), (1, b, 10)])
    check()
    run_extend(mem, [(1, b, 12), (5, c, 7)])
    check()
    for step in range(30):
        run_decode(mem, [(slot, req) for slot, req in live.items() if req is not b or step >= 5], pad, g)
        if step == 4:
            run_extend(mem, [(1, b, 9)])
        if step == 12:
            mem.free(3)
            del live[3]
            check()
            run_extend(mem, [(3, d, 17)])
            live[3] = d
        check()
    for slot in list(live):
        mem.free(slot)
    assert_all_back(mem)
    for req in (b, c, d):
        assert int(sum(lengths.sum() for lengths in req.lengths)) < LAYERS * KV_HEADS * req.done, \
            "nothing was evicted: the test would be vacuous"


@ignore_flex_attention_warnings
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_fused_fork_matches_private_copies(gate_only, key_gate):
    """A prompt prefilled once and forked into four requests decodes as four private
    requests would, the fork taking no token slot, slots held by several rows dropped
    by several in one step."""
    rule = _rule(gate_only, key_gate)
    g = torch.Generator().manual_seed(5)
    mem = _memory(rule, 300)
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
    assert mem.used_slots() == before
    for step in range(60):
        run_decode(mem, list(samples.items()))
        if step == 20:
            mem.free(1)
        for slot, req in samples.items():
            assert_same_memory(mem, slot, req)
        assert_pages_accounted(mem)
    for slot in samples:
        mem.free(slot)
    assert_all_back(mem)
    assert int(sum(lengths.sum() for lengths in samples[2].lengths)) < LAYERS * KV_HEADS * samples[2].done, \
        "nothing was evicted: the test would be vacuous"


@ignore_flex_attention_warnings
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_fused_shared_forks_decode_as_private_forks(gate_only, key_gate):
    """The prefix cache's flow fused: shared forks bit for bit private forks (outputs and
    memories), shared slots in use never above private."""
    rule = _rule(gate_only, key_gate)
    shared, _, _ = _run(rule, fused=True)
    private, _, _ = _run(rule, private_forks=True, fused=True)
    for (out_s, mem_s, used_s), (out_p, mem_p, used_p) in zip(shared, private):
        assert all(torch.equal(a, b) for a, b in zip(out_s, out_p))
        assert _same_memory(mem_s, mem_p) and used_s <= used_p


@ignore_flex_attention_warnings
@pytest.mark.parametrize("gate_only,key_gate", ARMS)
def test_fused_read_once_decodes_as_the_current_per_row_path(gate_only, key_gate):
    """The same flow fused and read once against the current path row by row: memories
    bit for bit, slots in use equal, outputs to fp32 rounding."""
    rule = _rule(gate_only, key_gate)
    once, _, _ = _run(rule, read_once=True, fused=True)
    rows, _, _ = _run(rule)
    for (out_o, mem_o, used_o), (out_r, mem_r, used_r) in zip(once, rows):
        assert _same_memory(mem_o, mem_r) and used_o == used_r
        for a, b in zip(out_o, out_r):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
