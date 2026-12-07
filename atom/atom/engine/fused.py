# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode: a layer's decode step and attention in three launches (the
step, the attention, the merge), and the gate's RMSNorm in one; on CUDA the
kernels of atom.engine.triton_fused, elsewhere the torch emulations here, program
by program, which stand in for them.

The step leaves each row's memory as atom.engine.decode.decode_step does: the
same entries in the same queue order, each with its token's slot contents (K, V,
position, key logit), holder count and R bit for bit, a group lane's keep bits,
R likewise, the same lengths and heads and as many free slots and
list pages, each free id unlisted. Which free id a take hands out may differ (a
program takes from below the top it read at launch and returns ids above it; the
merge's first program, or `settle`, then moves those down), so memories compare
through their rows, not their ids. Each program reads its row's due bucket at
its queue's front (and a RefMem group lane its store's, from the store's bucket starts), never
the whole memory. Inside the kernel the scores' arithmetic is torch's on CUDA op
for op; the emulation runs the float maths as the reference does (the same tensor
shapes and ops), so on the CPU it is the CPU's torch arithmetic, bit for bit.

The attention reads each row's queue in place (no page table) in splits, an
online softmax in fp32 per split, merged by log-sum-exp (atom.engine.share.merge's
contract); a group's store is read once for its lanes in the batch (its leader's
programs, the lanes' queries stacked in one dot), each lane through its keep
bits (RefMem) or the store's own R (one-shot).
"""

import contextlib
import functools

import torch

from atom.engine.decode import BITS, lanes_of
from atom.engine.pool import PagePool
from atom.engine.share import merge, state_columns
from atom.engine.state import LOG_HALF, gate_only_log_retention

NSPLIT = 16  # dense read once: splits of a row's own positions; the most splits of a row's queue
SSPLIT = 32  # splits of a group's store (dense: its shared prefix), read for all its lanes at once
GM = 16  # a group's lanes per pass over a store split
TILE = 64  # entries an attention program reads at once (dense; tiling() for the queues)
BT = 16  # queue entries the step reads at once
LT = 16  # scored entries per tile of the step
SETTLE_BLOCK = 1024
SCRATCH_REGIONS = 4  # atom.engine.triton_fused's scratch regions per row


def tiling(lanes: int) -> tuple[int, int]:
    """(splits, tile) of a decode batch's queues: 16 splits of 64 entries below 16
    lanes, 8 from 16, tiles of 32 from 128 (timed on an H200, CUDA graphs: 1, 16 and
    128 lanes of 4,000 tokens, 16 of 16,000)."""
    return (16 if lanes < 16 else 8), (64 if lanes < 128 else 32)


def _pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


class Buffers:
    """The fused decode's device state for a pool: the stacks' counters (zero between
    steps), a scratch row per decode row (`rows` at most) for `lanes` scored entries,
    and the partial attentions (NSPLIT + SSPLIT parts per row). Like the decode plan,
    they sit outside the KV budget."""

    def __init__(self, rows: int, lanes: int, gqa: int, head_dim: int, device):
        self.lanes, self.kp = lanes, _pow2(lanes)
        self.counters = torch.zeros(4, dtype=torch.int32, device=device)
        self.scratch = torch.zeros((rows, SCRATCH_REGIONS * self.kp), dtype=torch.int32, device=device)
        self.acc = torch.zeros((rows, NSPLIT + SSPLIT, gqa, head_dim), dtype=torch.float32, device=device)
        self.top = torch.zeros(self.acc.shape[:-1], dtype=torch.float32, device=device)
        self.mass = torch.zeros(self.acc.shape[:-1], dtype=torch.float32, device=device)


@functools.cache
def _inv(tau: float, device: str) -> float:
    """The factor torch multiplies by when it divides a float32 tensor by `tau` on this device."""
    return float(torch.ones((), dtype=torch.float32, device=device) / tau)


def prepare(tau: float, device):
    """What the fused kernels read from the device once (torch's factor for dividing by
    tau, torch's summation order), read here: call it outside any CUDA graph capture.
    Host values, cached per process: a release of the device memory leaves them valid.
    Fails where the probe finds no summation order."""
    device = torch.empty(0, device=device).device
    if device.type == "cuda":
        _inv(tau, str(device))
        _orders(device)


ORDERS = range(6)  # atom.engine.triton_fused._dot_torch's candidate orders


def dot_order_emulated(x: torch.Tensor, order: int) -> torch.Tensor:
    """triton_fused._dot_torch in torch: rows of x [N, 128] (fp32) summed in `order`, each add one rounding."""
    n = x.size(0)
    mode, warp = divmod(order, 2)
    if mode < 2:
        v = x.view(n, 32, 4) if mode == 0 else x.view(n, 4, 32).transpose(1, 2)
        s = (((0.0 + v[..., 0]) + (0.0 + v[..., 1])) + (0.0 + v[..., 2])) + (0.0 + v[..., 3])
    else:
        s = 0.0 + x
        s = s[:, :64] + s[:, 64:]
        s = s[:, :32] + s[:, 32:]
    while s.size(1) > 1:
        half = s.size(1) // 2
        s = s[:, :half] + s[:, half:] if warp == 0 else s[:, 0::2] + s[:, 1::2]
    return s[:, 0]


def spread_rows(g: torch.Generator, n: int) -> torch.Tensor:
    """[n, 128] fp32 rows of magnitudes spread over 2^-8..2^8, whose sums' rounding
    depends on the order of their adds (CPU)."""
    exponent = torch.randint(-8, 9, (n, 128), generator=g).float()
    return torch.randn((n, 128), generator=g) * torch.exp2(exponent)


def order_trials() -> list[list[torch.Tensor]]:
    """The rows the probe sums, per group of row counts (16 or more, fewer): every two
    candidate orders sum some rows of each group differently, so at most one can equal
    torch's on all of them."""
    g = torch.Generator().manual_seed(0)
    return [[spread_rows(g, n) for n in rows] for rows in ((16, 528, 4100), (1, 7, 8, 15))]


@functools.cache
def sum_orders(device: str):
    """The orders in which this process's torch sums a contiguous fp32 [N, 128] over its
    last axis on `device`, (N >= 16, N < 16), each found by summing the probe's rows
    (order_trials) with torch and with every candidate (on CUDA through the Triton
    kernel the fused kernels use) and keeping the one candidate equal to torch's bit for
    bit on every trial; None where none or several are. Torch builds differ: one sums
    rows of 128 as float4 lanes, another, vectorising only rows longer than 128, as
    lanes of stride 32, and, below 16 rows, in halves over all 128."""
    found = []
    for group in order_trials():
        trials = [(x, x.sum(-1)) for x in (x.to(device) for x in group)]
        match = [o for o in ORDERS if all(torch.equal(_dot_rows(x, o), ref) for x, ref in trials)]
        found.append(match[0] if len(match) == 1 else None)
    return tuple(found)


def _dot_rows(x, order: int):
    if not x.is_cuda:
        return dot_order_emulated(x, order)
    out = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    _kernels()._dot_probe_kernel[(-(-x.size(0) // 16),)](x.contiguous(), out, x.size(0), ORDER=order, BR=16,
                                                        num_warps=4, enable_fp_fusion=False)
    return out


def _orders(device) -> tuple[int, int]:
    big, small = sum_orders(str(device))
    if big is None or small is None:
        raise RuntimeError(f"the fused kernels cannot reproduce this torch's summation order on {device} "
                           f"(found {big, small}): decode without fused")
    return big, small


def _kernels():
    from atom.engine import triton_fused

    return triton_fused


@contextlib.contextmanager
def _exact_libdevice():
    """Launch options for kernels whose libdevice maths must be torch's: nvcc builds
    torch's kernels without flushing subnormals, while Triton links libdevice in its
    flushing variant unless told not to (an option from Triton 3.6; before it, the
    flag is withheld while the kernels inside compile)."""
    from triton.backends.nvidia import compiler

    if "enable_reflect_ftz" in compiler.CUDAOptions.__dataclass_fields__:
        yield dict(enable_reflect_ftz=False)
        return
    saved = compiler.nvidia.set_nvvm_reflect_ftz
    compiler.nvidia.set_nvvm_reflect_ftz = lambda module: None
    try:
        yield {}
    finally:
        compiler.nvidia.set_nvvm_reflect_ftz = saved


# ---------------------------------------------------------------- the step


def decode_step(pool: PagePool, table, lengths, heads, rows, positions, new_k, new_v, logit, feature, bufs: Buffers, *,
                window: int, max_context_length: int, score_scale: float, initial_alpha_bias: float, tau: float,
                gate_only: bool = False, active=None, gate=None, group=None, settle: bool = True):
    """decode_step's memory (see the module docstring) in one launch. Row i of `rows`
    (n of them) is lane i // KV, head i % KV of new_k, new_v [B, KV, head_dim],
    feature [B, KV, head_dim] (any strides; None under gate_only) and logit [B, KV]:
    the key logit as decode_step takes it, or, with `gate` = (alpha_scale,
    alpha_offset), the gate projection (bfloat16) it is computed from
    (sglang_atom.core.key_logit's tail). `group` = (store_rows, starts, base) as decode_step
    takes it. With `settle` the stacks settle after the step; without, the next merge
    settles them (fused attention follows)."""
    n, kv = rows.numel(), new_k.size(1)
    lanes = lanes_of(max_context_length, window)
    assert lanes <= bufs.lanes and n <= bufs.scratch.size(0) and n == new_k.size(0) * kv, (lanes, n, new_k.shape)
    active = torch.ones(n, dtype=torch.bool, device=rows.device) if active is None else active
    group = None if gate_only else group
    scorer = dict(window=window, lanes=lanes, score_scale=score_scale, initial_alpha_bias=initial_alpha_bias,
                  tau=tau, gate_only=gate_only, gate=gate)
    run = _step_triton if pool.k.is_cuda else _step_emulated
    run(pool, table, lengths, heads, rows, positions, active, new_k, new_v, logit, feature, bufs, group, **scorer)
    if settle:
        settle_stacks(pool, bufs)


def _step_triton(pool, table, lengths, heads, rows, positions, active, new_k, new_v, logit, feature, bufs, group, *,
                 window, lanes, score_scale, initial_alpha_bias, tau, gate_only, gate):
    n, head_dim, size = rows.numel(), pool.k.size(-1), pool.page_size
    assert head_dim == 128, "the step's float order is torch's for rows of 128"
    assert table.stride(1) == 1 and positions.dtype == torch.int32 and heads.dtype == torch.int32
    assert gate is None or logit.dtype == torch.bfloat16
    dummy = pool.pos
    f = feature if feature is not None else new_k
    assert new_k.stride(2) == new_v.stride(2) == f.stride(2) == 1, "head_dim must be the inputs' innermost axis"
    store_rows, starts, base = group if group is not None else (dummy, dummy.view(1, -1), 0)
    big, small = _orders(pool.k.device)
    order = big if n * (lanes + 1) >= 16 else small  # the reference sums [n, lanes + 1, 128]
    args = (pool.k, pool.v, pool.pos, pool.bias if pool.bias is not None else dummy, pool.holders, pool.lists, pool.r,
            pool.slots.stack, pool.slots.top, pool.pages.stack, pool.pages.top, pool.short.view(torch.uint8),
            bufs.counters, table, table.stride(0), lengths, heads, rows, positions, active.view(torch.uint8),
            new_k, new_k.stride(0), new_k.stride(1), new_v, new_v.stride(0), new_v.stride(1),
            logit, logit.stride(0), logit.stride(1), f, f.stride(0), f.stride(1), bufs.scratch, bufs.scratch.stride(0),
            store_rows, starts, starts.stride(0), base, pool.slots.sink, pool.sink, table.size(1), score_scale,
            initial_alpha_bias,
            _inv(tau, str(pool.k.device)), 1.0 if gate is None else gate[0], 0.0 if gate is None else gate[1])
    with _exact_libdevice() as exact:
        _kernels()._step_kernel[(n,)](
            *args, KV=new_k.size(1), D=head_dim, WINDOW=window, PAGE=size, LANES=lanes, KP=bufs.kp, BT=BT, LT=LT,
            DROP=_pow2(-(-lanes // size) + 1), GROW=_pow2(-(-(lanes + 1) // size) + 1), GATE_ONLY=gate_only,
            KEY_BIAS=pool.bias is not None, RAW=gate is not None, GROUP=group is not None, BITS=BITS, ORDER=order,
            num_warps=4, enable_fp_fusion=False, **exact)


def key_logit_of(logit, gate, gate_only: bool):
    """The key logit from the gate projection (`gate` = (alpha_scale, alpha_offset)),
    as sglang_atom.core.key_logit computes it; `logit` itself when gate is None."""
    if gate is None:
        return logit
    g = logit * gate[0]
    return -(g - gate[1]).float() * 1.0 if gate_only else -g


def _push(stack, top: int, counters, at: int, ids: torch.Tensor):
    """Ids pushed above the top read at launch, through counter `at`."""
    base = int(counters[at])
    counters[at] += ids.numel()
    stack.stack[top + base + torch.arange(ids.numel(), device=ids.device)] = ids.to(torch.int32)


def _pop(stack, top: int, counters, at: int, count: int, short) -> list:
    """`count` ids taken from below the top read at launch, through counter `at` (the sink when short)."""
    base = int(counters[at])
    counters[at] += count
    out = []
    for u in range(count):
        index = top - 1 - base - u
        if index < 0:
            short.fill_(True)
        out.append(int(stack.stack[index]) if index >= 0 else stack.sink)
    return out


def _release(pool, slots: torch.Tensor, top_s: int, counters):
    """One holder less for each slot (distinct); those left with none pushed in order."""
    old = pool.holders[slots].clone()
    pool.holders[slots] -= 1
    _push(pool.slots, top_s, counters, 1, slots[old == 1])


def _bucket(tile, length: int, member_of):
    """A due bucket read BT entries at a time from entry 0 (its leading run of members):
    member_of(j) -> (members [BT], payload) per tile; yields each tile's run and payload."""
    j0, go = 0, length > 0
    lane = torch.arange(BT, device=tile.device)
    while go:
        member, payload = member_of(j0 + lane)
        run = int(torch.where(member, BT, lane).min())
        yield lane < run, run, payload
        j0 += BT
        go = run == BT and j0 < length


def _step_emulated(pool, table, lengths, heads, rows, positions, active, new_k, new_v, logit, feature, bufs, group, *,
                   window, lanes, score_scale, initial_alpha_bias, tau, gate_only, gate):
    """_step_kernel program by program (in program order: one interleaving of the
    kernel's atomics), its float maths as the reference's."""
    n, size, cols = rows.numel(), pool.page_size, table.size(1)
    device = pool.k.device
    counters, lists, rr = bufs.counters, pool.lists.view(-1), pool.r.view(-1)
    top_s, top_p = int(pool.slots.top), int(pool.pages.top)  # read at launch
    key = key_logit_of(logit, gate, gate_only).reshape(n)
    nk, nv = new_k.reshape(n, -1), new_v.reshape(n, -1)
    new_r = gate_only_log_retention(key, tau) if gate_only else None
    # each lane's scored entries packed as the reference packs them: the queue's survivors,
    # the store's kept entries, the new token in the last lane
    index = torch.full((n, lanes + 1), pool.sink * size, dtype=torch.long, device=device)
    dec_slot = torch.full((n, lanes + 1), pool.slots.sink, dtype=torch.long, device=device)
    decided = torch.zeros((n, lanes + 1), dtype=torch.bool, device=device)
    for i in range(n):
        if not bool(active[i]):
            continue
        row, position = int(rows[i]), int(positions[i])
        length, head, tab = int(lengths[row]), int(heads[row]), table[row]
        srow = -1 if group is None else int(group[0][i])
        stored = int(lengths[srow]) if srow >= 0 else 0
        first = -(-stored // size)
        span = (cols - first) * size

        def queue_tile(j):
            on = j < length
            at = (head + j) % span
            loc = torch.where(on, tab[first + at // size].long(), 0) * size + at % size
            slot = torch.where(on, lists[loc], 0).long()
            return on & ((position - torch.where(on, pool.pos[slot], 0)) % window == 0), (loc, slot)

        survivors, surv_r, nb, ev = [], [], 0, 0
        for due, run, (loc, slot) in _bucket(tab, length, queue_tile):
            r = torch.where(due, rr[loc], 0.0)
            evict, keep = due & (r < LOG_HALF), due & (r >= LOG_HALF)
            _release(pool, slot[evict], top_s, counters)
            survivors.append(slot[keep])
            surv_r.append(r[keep])
            nb, ev = nb + run, ev + int(evict.sum())
        survivors = torch.cat(survivors) if survivors else torch.zeros(0, dtype=torch.long, device=device)
        surv_r = torch.cat(surv_r) if surv_r else torch.zeros(0, device=device)

        kept_loc, kept_slot = [], []
        if srow >= 0:
            starts = group[1][srow - group[2]]
            bucket = (position - int(starts[window + 1])) % window
            lo, hi = int(starts[bucket]), int(starts[bucket + 1])
            shead, stab = int(heads[srow]), table[srow]
            for e0 in range(lo, hi, BT):
                e = e0 + torch.arange(BT, device=device)
                due = e < hi
                at = (shead + e) % (cols * size)
                slot = torch.where(due, lists[torch.where(due, stab[at // size].long(), 0) * size + at % size], 0).long()
                page = torch.where(due, tab[(e // size).clamp(max=cols - 1)].long(), 0)
                wloc, bit, rloc = page * size + (e % size) // BITS, (e % size) % BITS, page * size + e % size
                held = due & ((torch.where(due, lists[wloc], 0) >> bit) & 1).bool()
                sr = torch.where(held, rr[rloc], 0.0)
                sev, skp = held & (sr < LOG_HALF), held & (sr >= LOG_HALF)
                lists.index_put_((wloc[sev],), -(torch.ones_like(bit[sev]) << bit[sev]).to(lists.dtype), accumulate=True)
                _release(pool, slot[sev], top_s, counters)
                kept_loc.append(rloc[skp])
                kept_slot.append(slot[skp])

        # list pages: the front's emptied pages serve the back first, the rest pushed above the
        # top, the back's others taken from below it
        qcols, s = cols - first, survivors.numel()
        dropped = tab[[first + p % qcols for p in range(head // size, (head + nb) // size)]].clone()
        start = -(-(head + length) // size) if length else head // size
        grow = [first + (start + u) % qcols for u in range(max((head + length + s) // size - start + 1, 0))]
        reused = min(len(grow), dropped.numel())
        _push(pool.pages, top_p, counters, 3, dropped[reused:])
        tab[[first + p % qcols for p in range(head // size, (head + nb) // size)]] = pool.sink
        pages = dropped[:reused].tolist() + _pop(pool.pages, top_p, counters, 2, len(grow) - reused, pool.short)
        for col, page in zip(grow, pages):
            tab[col] = page

        def at_back(x):
            at = (head + length + x) % span
            return tab[first + at // size].long() * size + at % size

        surv_loc = at_back(torch.arange(s, device=device)) if s else torch.zeros(0, dtype=torch.long, device=device)
        lists[surv_loc] = survivors.to(lists.dtype)
        rr[surv_loc] = surv_r
        (slot,) = _pop(pool.slots, top_s, counters, 0, 1, pool.short)
        pool.k[slot, 0, 0], pool.v[slot, 0, 0], pool.pos[slot], pool.holders[slot] = nk[i], nv[i], position, 1
        if pool.bias is not None:
            pool.bias[slot] = key[i].float()
        e_loc = int(at_back(torch.tensor(s, device=device)))
        lists[e_loc] = slot
        rr[e_loc] = new_r[i] if gate_only else 0.0
        lengths[row], heads[row] = length - ev + 1, (head + nb) % span
        if not gate_only:
            locs = torch.cat([surv_loc] + kept_loc)
            slots = torch.cat([survivors] + kept_slot)
            m = locs.numel()
            index[i, :m], dec_slot[i, :m], decided[i, :m] = locs, slots, True
            index[i, lanes], dec_slot[i, lanes], decided[i, lanes] = e_loc, slot, True
    if gate_only:
        return
    # the float maths of decode_step, on the same shapes and lanes
    keys, f = pool.k[dec_slot, 0, 0].float(), feature.reshape(n, -1).float()
    scores = (keys * f[:, None, :]).sum(-1) * score_scale + initial_alpha_bias
    if pool.bias is not None:
        scores = scores + pool.bias[dec_slot]
    delta = torch.where(decided, torch.nn.functional.logsigmoid(scores / tau), 0.0)
    rr.scatter_add_(0, index.reshape(-1), delta.reshape(-1))


def settle_stacks(pool: PagePool, bufs: Buffers):
    """The ids a step pushed above each stack's top moved down onto those it took; the top follows."""
    if pool.k.is_cuda:
        _kernels()._settle_kernel[(1,)](pool.slots.stack, pool.slots.top, pool.pages.stack, pool.pages.top,
                                        bufs.counters, BLOCK=SETTLE_BLOCK)
    else:
        _settle_emulated(pool, bufs.counters)


def _settle_emulated(pool, counters):
    for stack, pop, push in ((pool.slots, 0, 1), (pool.pages, 2, 3)):
        top0, taken, pushed = int(stack.top), int(counters[pop]), int(counters[push])
        base = top0 - taken
        for c in range(0, pushed, SETTLE_BLOCK):
            j = torch.arange(c, min(c + SETTLE_BLOCK, pushed), device=stack.stack.device)
            ids = stack.stack[top0 + j].clone()
            keep = base + j >= 0
            stack.stack[(base + j)[keep]] = ids[keep]
        stack.top.fill_(base + pushed)
        counters[pop] = counters[push] = 0


# ---------------------------------------------------------------- the attention


def attend(q, pool: PagePool, table, lengths, heads, rows, bufs: Buffers, scale: float, *, kv_heads: int,
           group=None, gate_only: bool = False):
    """Each row's attention over its whole memory, q [n, gqa, head_dim] -> [n, gqa,
    head_dim] in q's dtype (a row with no entries reads zeros): its queue in
    tiling(lanes) splits; with `group` = (store_rows, lane_group, leader, count,
    members) (atom.engine.share.group_plan's leaders, counts and members; store row -1
    for a row in no group) each group's store once for its lanes in SSPLIT splits,
    each lane through its keep bits (RefMem) or the store's R (one-shot). The merge
    settles the stacks after a step left them unsettled."""
    n, gqa, head_dim = q.shape
    lanes = n // kv_heads
    nsplit, tile = tiling(lanes)
    parts = nsplit + (SSPLIT if group is not None else 0)
    if not q.is_cuda:
        _attend_emulated(q, pool, table, lengths, heads, rows, bufs, scale, nsplit, tile, group, gate_only)
        _settle_emulated(pool, bufs.counters)
        return merge(bufs.acc[:n, :parts], bufs.top[:n, :parts], bufs.mass[:n, :parts], q.dtype)
    assert q.is_contiguous() and head_dim & (head_dim - 1) == 0 and pool.v.dtype == torch.bfloat16
    assert heads.dtype == torch.int32 and table.stride(1) == 1
    store_rows, lane_group, leader, count, members = group if group is not None else (rows,) * 5
    assert group is None or (gqa & (gqa - 1) == 0 and gqa <= 16 and members.stride(0) == lanes)
    piece = keep_piece(pool.page_size) if group is not None and not gate_only else 32  # 32: no keep bits read
    assert tile % piece == 0, (tile, piece)
    _kernels()._attend_kernel[(n, max(nsplit, SSPLIT if group is not None else 0), 2 if group is not None else 1)](
        q, pool.k, pool.v, pool.lists, pool.r, table, table.stride(0), lengths, heads, rows, store_rows, lane_group,
        leader, count, members, lanes, table.size(1), bufs.acc, bufs.top, bufs.mass, scale, KV=kv_heads, GQA=gqa,
        D=head_dim, PAGE=pool.page_size, NSPLIT=nsplit, SSPLIT=SSPLIT, STRIDE=bufs.acc.size(1), TILE=tile, GM=GM,
        RP=max(_pow2(gqa), 16), GROUP=group is not None, KEEP_BITS=not gate_only, BITS=BITS, PIECE=piece, num_warps=4)
    return _merge_triton(q, bufs, parts, pool)


def _merge_triton(q, bufs, parts: int, pool=None):
    """Each row's first `parts` partial attentions merged; with a pool, its stacks settled."""
    n, gqa, head_dim = q.shape
    out = torch.empty_like(q)
    stacks = (pool.slots.stack, pool.slots.top, pool.pages.stack, pool.pages.top, bufs.counters) if pool is not None \
        else (bufs.acc,) * 5
    _kernels()._merge_kernel[(n,)](bufs.acc, bufs.top, bufs.mass, out, *stacks, STRIDE=bufs.acc.size(1), PARTS=parts,
                                   PP=_pow2(parts), GQA=gqa, GP=_pow2(gqa), D=head_dim, SETTLE=pool is not None,
                                   BLOCK=SETTLE_BLOCK, num_warps=4)
    return out


def _chunks(lengths: torch.Tensor, splits: int, tile: int = TILE):
    """Each row's split length: split k reads entries [k chunk, min(length, (k + 1) chunk))."""
    return -(-(-(-lengths // splits)) // tile) * tile


def _partial(q, keys, values, valid, scale):
    """One split's online softmax as the kernels keep it (its tiles as one block): the
    unnormalised output, the max score and the mass (q [n, gqa, D]; keys, values [n, T,
    D]); with bfloat16 values, P V from P's two bfloat16 parts, as on tensor cores."""
    s = torch.einsum("ngd,ntd->ngt", q.float(), keys.float()) * scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    top = s.amax(-1)
    empty = top == float("-inf")
    p = torch.where(empty[..., None], 0.0, torch.exp(s - top[..., None]))
    if values.dtype == torch.bfloat16:
        hi = p.to(torch.bfloat16).float()
        lo = (p - hi).to(torch.bfloat16).float()
        out = torch.einsum("ngt,ntd->ngd", hi, values.float()) + torch.einsum("ngt,ntd->ngd", lo, values.float())
    else:
        out = torch.einsum("ngt,ntd->ngd", p, values.float())
    return out, top, p.sum(-1)


def _split_parts(q, bufs, first: int, splits: int, length, entries, scale, tile: int = TILE):
    """Parts [first, first + splits) of each row: split k of its `length` entries, whose
    keys and values `entries(e, valid)` gives (e [n, width] entry indices)."""
    n = q.size(0)
    chunk = _chunks(length, splits, tile)
    width = max(int(chunk.max()), 1)
    for k in range(splits):
        lo = k * chunk
        e = lo[:, None] + torch.arange(width, device=q.device)[None, :]
        valid = e < torch.minimum(length, lo + chunk)[:, None]
        keys, values, valid = entries(e, valid)
        acc, top, mass = _partial(q, keys, values, valid, scale)
        bufs.acc[:n, first + k], bufs.top[:n, first + k], bufs.mass[:n, first + k] = acc, top, mass


def keep_piece(page_size: int) -> int:
    """The entries of a piece of a tile's keep bits (on one state page): 32, or a
    smaller page whole."""
    assert page_size % 32 == 0 or 32 % page_size == 0, page_size
    return min(32, page_size)


def keep_bits(pool: PagePool, tab: torch.Tensor, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The store pass's keep bits (triton_fused._store_pass) of store entries e [n, m]
    of group lanes whose tables are tab [n, cols] (long), False where not valid: the
    entry's piece (keep_piece entries) from its state page's two words (the piece's
    first and the next), joined in int32 as the kernel joins them, the entry's bit
    shifted out of the join."""
    size = pool.page_size
    piece = keep_piece(size)
    po = e - e % piece
    page = torch.where(valid, tab.gather(1, (po // size).clamp(max=tab.size(1) - 1)), pool.sink)
    pw, pb = (po % size) // BITS, ((po % size) % BITS).to(torch.int32)
    w_lo = pool.lists[page, pw]
    w_hi = torch.where(pw + 1 <= (size - 1) // BITS, pool.lists[page, (pw + 1).clamp(max=size - 1)], 0)
    join = (w_lo >> pb) | (w_hi << (BITS - pb))
    return valid & (((join >> (e % piece).to(torch.int32)) & 1) != 0)


def _attend_emulated(q, pool, table, lengths, heads, rows, bufs, scale, nsplit, tile, group, gate_only):
    """_attend_kernel: each (row, split) over its queue, then each group lane's store
    splits through its mask (a row in no group: empty)."""
    size, cols = pool.page_size, table.size(1)
    n = rows.numel()
    tab, head = table[rows].long(), heads[rows].long()
    store_rows = group[0] if group is not None else torch.full((n,), -1, device=q.device)
    first = state_columns(pool, lengths, store_rows, gate_only)
    span = (cols - first) * size

    def queue(e, valid):
        at = (head[:, None] + e) % span[:, None]
        page = tab.gather(1, (first[:, None] + at // size).clamp(max=cols - 1))
        slot = torch.where(valid, pool.lists[page, at % size], pool.slots.sink).long()
        return pool.k[slot, 0, 0], pool.v[slot, 0, 0], valid

    _split_parts(q, bufs, 0, nsplit, lengths[rows].long(), queue, scale, tile)
    if group is None:
        return
    has = store_rows >= 0
    srow = store_rows.clamp(min=0).long()
    stab, shead = table[srow].long(), heads[srow].long()

    def store(e, valid):
        at = (shead[:, None] + e) % (cols * size)
        loc = stab.gather(1, (at // size).clamp(max=cols - 1)) * size + at % size
        slot = torch.where(valid, pool.lists.view(-1)[loc], pool.slots.sink).long()
        valid = valid & (pool.r.view(-1)[loc] >= LOG_HALF) if gate_only else keep_bits(pool, tab, e, valid)
        return pool.k[slot, 0, 0], pool.v[slot, 0, 0], valid

    _split_parts(q, bufs, nsplit, SSPLIT, torch.where(has, lengths[srow].long(), 0), store, scale, tile)


def attend_dense_once(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared, plan, bufs, scale: float):
    """atom.engine.share.attend_dense's result read once in one launch and the merge
    (atom.engine.triton_share.attend_dense_triton's arguments; `bufs` a Buffers, its
    partial attentions used): each group's shared prefix read once in SSPLIT splits,
    each row's own positions in NSPLIT."""
    leader, count, members = plan
    n, gqa, head_dim = q.shape
    lanes, kv = slots.numel(), k_buffer.size(1)
    if not q.is_cuda:
        _attend_dense_once_emulated(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared, bufs, scale)
        return merge(bufs.acc[:n], bufs.top[:n], bufs.mass[:n], q.dtype)
    assert q.is_contiguous() and k_buffer.is_contiguous() and gqa & (gqa - 1) == 0 and gqa <= 16
    assert members.stride(0) == lanes and req_to_token.stride(1) == 1 and n == lanes * kv
    assert v_buffer.dtype == torch.bfloat16
    _kernels()._attend_dense_once_kernel[(n, max(SSPLIT, NSPLIT), 2)](
        q, k_buffer, v_buffer, req_to_token, req_to_token.stride(0), slots, shared, seq_lens, leader, count, members,
        lanes, bufs.acc, bufs.top, bufs.mass, scale, KV=kv, GQA=gqa, D=head_dim, SSPLIT=SSPLIT, NSPLIT=NSPLIT,
        TILE=TILE, GM=GM, RP=16, num_warps=4)
    return _merge_triton(q, bufs, SSPLIT + NSPLIT)


def _attend_dense_once_emulated(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared, bufs, scale):
    """_attend_dense_once_kernel: per row, its shared prefix's splits, then its own positions' splits."""
    n, kv = q.size(0), k_buffer.size(1)
    lane = torch.arange(n, device=q.device) // kv
    head = torch.arange(n, device=q.device) % kv
    slot = slots.long()[lane]
    first = shared[slot].long()

    def positions(start):
        def tokens(e, valid):
            token = req_to_token[slot[:, None], (start[:, None] + e).clamp(max=req_to_token.size(1) - 1)].long()
            return k_buffer[token, head[:, None]], v_buffer[token, head[:, None]], valid
        return tokens

    _split_parts(q, bufs, 0, SSPLIT, first, positions(torch.zeros_like(first)), scale)
    _split_parts(q, bufs, SSPLIT, NSPLIT, seq_lens.long()[lane] - first, positions(first), scale)


# ---------------------------------------------------------------- prefill: the chunk's decisions and the carry

PREFILL_TOKENS = 64  # tokens per program of the prefill kernels


def _fusable(k, feature, gate_only) -> bool:
    return k.is_cuda and not gate_only and feature is not None and k.size(-1) == 128


def chunk_state(k, feature, key_bias, *, window: int, score_scale: float, initial_alpha_bias: float, tau: float,
                gate_only: bool = False):
    """atom.engine.state.compute_multi_window_inference_state for a prefill chunk's own
    tokens (whole rows): k, feature [n, C, head_dim] (any strides), key_bias [n, C] or
    None -> death [n, C] (int64), log_retention [n, C], bit for bit. One launch on CUDA
    (RefMem); elsewhere, and one-shot, the torch function."""
    from atom.engine.state import NEVER_EVICTED, compute_multi_window_inference_state

    if not _fusable(k, feature, gate_only):
        return compute_multi_window_inference_state(
            key_low_rank=None if gate_only else k[None], boundary_low_rank=None if gate_only else feature[None],
            key_bias=None if key_bias is None else key_bias[None], gate_only=gate_only, window_size=window,
            score_scale=score_scale, initial_alpha_bias=initial_alpha_bias, tau=tau)
    n, chunk, head_dim = k.shape
    big, small = _orders(k.device)
    death = torch.empty((n, chunk), dtype=torch.int64, device=k.device)
    r = torch.empty((n, chunk), dtype=torch.float32, device=k.device)
    kb = key_bias if key_bias is not None else r
    with _exact_libdevice() as exact:
        _kernels()._chunk_state_kernel[(n, -(-chunk // PREFILL_TOKENS))](
            k, k.stride(0), k.stride(1), feature, feature.stride(0), feature.stride(1), kb, kb.stride(0),
            kb.stride(1), death, r, chunk, n, score_scale, initial_alpha_bias, _inv(tau, str(k.device)),
            WINDOW=window, D=head_dim, BT=PREFILL_TOKENS, KEY_BIAS=key_bias is not None, NEVER=NEVER_EVICTED,
            BIG=big, SMALL=small, num_warps=4,
            enable_fp_fusion=False, **exact)
    return death, r


def carry_state(key_features, feature, log_retention, orig_pos, start: int, chunk: int, key_bias, *, window: int,
                score_scale: float, initial_alpha_bias: float, tau: float, gate_only: bool = False):
    """atom.engine.state.advance_multi_window_carried_state for the tokens in memory
    through a chunk of `chunk` tokens starting at `start` (the same for every row):
    key_features [n, M, head_dim], feature [n, C, head_dim] (None one-shot),
    log_retention [n, M], orig_pos [n, M], key_bias
    [n, M] or None -> death [n, M], log_retention [n, M], bit for bit. One launch on CUDA
    (RefMem); elsewhere, and one-shot, the torch function."""
    from atom.engine.state import NEVER_EVICTED, advance_multi_window_carried_state, carry_slice

    n, tokens = orig_pos.shape
    if not _fusable(key_features, feature, gate_only):
        return advance_multi_window_carried_state(
            key_features=key_features, boundary_low_rank=feature, log_retention=log_retention, orig_pos=orig_pos,
            start=torch.full((n,), start, device=orig_pos.device), key_bias=key_bias, gate_only=gate_only,
            chunk_len=chunk, window_size=window, score_scale=score_scale, initial_alpha_bias=initial_alpha_bias,
            tau=tau)
    big, small = _orders(orig_pos.device)
    span = carry_slice(n, key_features.size(-1), chunk)  # the reference's token slice: its sums' row counts
    death = torch.empty((n, tokens), dtype=torch.int64, device=orig_pos.device)
    r = torch.empty((n, tokens), dtype=torch.float32, device=orig_pos.device)
    r_in = log_retention.float().contiguous()
    kb = key_bias if key_bias is not None else r_in
    with _exact_libdevice() as exact:
        _kernels()._carry_kernel[(n, max(-(-tokens // PREFILL_TOKENS), 1))](
            key_features, key_features.stride(0), key_features.stride(1), feature, feature.stride(0),
            feature.stride(1), kb, kb.stride(0), kb.stride(1), r_in, orig_pos, orig_pos.stride(0), death, r, tokens,
            start, chunk, span, n, score_scale, initial_alpha_bias, _inv(tau, str(orig_pos.device)), WINDOW=window,
            D=key_features.size(-1), BT=PREFILL_TOKENS, KEY_BIAS=key_bias is not None, NEVER=NEVER_EVICTED,
            BIG=big, SMALL=small,
            num_warps=4, enable_fp_fusion=False, **exact)
    return death, r


# ---------------------------------------------------------------- the gate's RMSNorm


def norm_lanes(tokens: int, width: int) -> int | None:
    """The lanes torch's CUDA mean (ATen Reduce.cuh) gives a row of a contiguous fp32
    [tokens, width] reduced over its last axis: float4 loads, a block of at most 512
    threads, `tokens` rows filling up to 16 of its warps; None where its plan differs
    from the kernel's (no float4 loads, or a split across warps or blocks)."""
    if width < 128 or width % 4:
        return None
    last_pow2 = lambda x: 1 << (int(x).bit_length() - 1)
    dim0 = width // 4
    dim0_pow2 = last_pow2(dim0) if dim0 < 512 else 512
    dim1_pow2 = last_pow2(tokens) if tokens < 512 else 512
    width_ = min(dim0_pow2, 32)
    height = min(dim1_pow2, 512 // width_)
    width_ = min(dim0_pow2, 512 // height)
    if -(-width // width_) >= min(height * 16, 256):  # torch would split the row across warps
        return None
    return width_


def _rms_norm_ops(x, weight, eps):
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


@functools.cache
def norm_verified(device: str, width: int) -> bool:
    """Whether the one-launch RMSNorm equals the op-by-op one bit for bit on `device` at
    this width, for batches giving each of torch's lane counts (checked once; the norm
    otherwise runs op by op; off CUDA there is no launch)."""
    if not device.startswith("cuda") or norm_lanes(1, width) is None:
        return False
    g = torch.Generator().manual_seed(1)
    weight = (torch.randn(width, generator=g) * 0.2 + 1).to(torch.bfloat16).to(device)
    for tokens in (1, 2, 3, 4, 8, 16, 33):
        x = (torch.randn((tokens, width), generator=g) * 20).to(torch.bfloat16).to(device)
        if not torch.equal(_rms_norm_launch(x, weight, 1e-6).view(torch.int16),
                           _rms_norm_ops(x, weight, 1e-6).view(torch.int16)):
            return False
    return True


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """sglang_atom.core.rms_norm (the HF Qwen3RMSNorm op for op), bit for bit: on CUDA
    one launch for a bfloat16 x [tokens, width] (contiguous rows) where that launch was
    verified on this device, else those ops."""
    lanes = norm_lanes(x.size(0), x.size(1)) if x.is_cuda and x.dim() == 2 else None
    if lanes is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.stride(1) != 1 \
            or not norm_verified(str(x.device), x.size(1)):
        return _rms_norm_ops(x, weight, eps)
    return _rms_norm_launch(x, weight, eps)


def _rms_norm_launch(x, weight, eps):
    tokens, width = x.shape
    lanes = norm_lanes(tokens, width)
    out = torch.empty((tokens, width), dtype=x.dtype, device=x.device)
    inv_n = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(width), dtype=torch.float32))
    with _exact_libdevice() as exact:
        _kernels()._rms_norm_kernel[(tokens,)](x, x.stride(0), weight, out, out.stride(0), eps, inv_n, N=width,
                                               BW=lanes, NJ=-(-(width // 4) // lanes), NP=_pow2(width), num_warps=4,
                                               enable_fp_fusion=False, **exact)
    return out
