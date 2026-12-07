# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the fused decode (atom.engine.fused: the host entry points, and
the torch emulations that stand in for these kernels off CUDA).

- The step: one program per row does decode_step's work on its row: its
  queue's due bucket read at the front a tile at a time until the bucket ends
  (with a RefMem group lane, its store's due bucket, its range from the store's
  bucket starts, through the lane's keep bits and R), the release of the evicted entries' slots (holder counts by
  atomics, a slot left with none pushed once; a store entry's keep bit cleared),
  the front's emptied list pages returned and the back's taken, the survivors
  and the new token appended at the back, and the scores added into R by float
  atomics, their arithmetic torch's on CUDA op for op: products summed as torch
  sums a contiguous fp32 [*, 128] (float4 lanes, the 32 lanes folded in halves),
  each scalar op rounded on its own (no contraction: the kernel compiles without
  fp fusion), the reciprocal of tau as torch divides by a host scalar,
  log-sigmoid as min(0, x) - log1p(exp(-|x|)) through libdevice (linked without
  flushing subnormals, as nvcc builds torch).
- Stacks inside the step: a program takes ids from below the top read at launch
  and returns ids above it, each through a counter; the merge's first program
  (`_settle`) moves the returned ids down onto the taken ones and sets the top.
- The attention: one program per (row, split) walks the row's queue in tiles of
  TILE entries, an online softmax on bf16 tensor cores (scores from bf16 dots,
  the mass in fp32, P V from P's two bf16 parts, hi and lo, accumulated in fp32);
  consecutive programs read the same split of the lanes' rows of one KV head, so
  a group's reads of shared slots meet in L2. With groups, a second program per
  (row, split) runs the group leaders' passes over their stores (SSPLIT splits, a
  group's lanes stacked in one dot, each lane's scores masked by its keep bits or
  the store's own R). The merge: one program per row, log-sum-exp over the splits
  in fp32, rounded once.
- The gate's RMSNorm (sglang_atom.core.rms_norm, the HF Qwen3RMSNorm op for op) in
  one program per token, its mean summed as torch's CUDA mean sums a contiguous
  fp32 row: float4 lanes, as many lanes as torch's block gives the batch, folded
  in halves.
- Prefill: a chunk's own decisions and the carry of the memory through it
  (atom.engine.state's functions), one program per block of a row's tokens, each
  token's crossings in order, the scores' arithmetic as the step's.
"""

import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice

LOG_HALF_F32 = tl.constexpr(-0.6931471824645996)  # float32(log 1/2), the threshold as the step compares R
# scratch regions of a step program's row, each KP lanes: the queue's survivors (slot, R bits) and
# the store's kept entries (slot, store entry)
S_SLOT, S_R, K_SLOT, K_E = tl.constexpr(0), tl.constexpr(1), tl.constexpr(2), tl.constexpr(3)
SCRATCH_REGIONS = 4
# the stacks' counters
SLOT_POP, SLOT_PUSH, PAGE_POP, PAGE_PUSH = tl.constexpr(0), tl.constexpr(1), tl.constexpr(2), tl.constexpr(3)


@triton.jit
def _fold(s, R: tl.constexpr, H: tl.constexpr):
    """s [R, 2 H] -> [R, H]: lane t plus lane t + H."""
    s = tl.permute(tl.reshape(s, [R, 2, H]), (0, 2, 1))
    lo, hi = tl.split(s)
    return lo + hi


@triton.jit
def _pair(s, R: tl.constexpr, H: tl.constexpr):
    """s [R, 2 H] -> [R, H]: lane 2t plus lane 2t + 1."""
    lo, hi = tl.split(tl.reshape(s, [R, H, 2]))
    return lo + hi


@triton.jit
def _lanes(s, R: tl.constexpr, WARP: tl.constexpr):
    """32 lanes [R, 32] reduced as a warp's shuffles reduce them: WARP 0 folds halves
    (offsets 16, 8, 4, 2, 1 down), WARP 1 adds neighbours (offsets 1, 2, 4, 8, 16)."""
    if WARP == 0:
        s = _fold(_fold(_fold(_fold(_fold(s, R, 16), R, 8), R, 4), R, 2), R, 1)
    else:
        s = _pair(_pair(_pair(_pair(_pair(s, R, 16), R, 8), R, 4), R, 2), R, 1)
    return tl.reshape(s, [R])


@triton.jit
def _dot_torch(x, R: tl.constexpr, ORDER: tl.constexpr):
    """x [R, 128] fp32 summed over its last axis in one of the orders torch's CUDA
    reduction (ATen Reduce.cuh) sums a contiguous fp32 row of 128 in (atom.engine.fused
    finds which at startup): ORDER // 2 is the lanes' loads (0: lane t a float4,
    x[4t .. 4t + 3]; 1: lane t x[t], x[t + 32], x[t + 64], x[t + 96]; 2: one element a
    lane over 128 lanes folded in halves to 32), each lane's values added in order from
    0; ORDER % 2 the warp's reduction (_lanes)."""
    MODE: tl.constexpr = ORDER // 2
    if MODE == 0:
        a, b = tl.split(tl.reshape(x, [R, 32, 2, 2]))
    elif MODE == 1:
        a, b = tl.split(tl.reshape(tl.permute(tl.reshape(x, [R, 4, 32]), (0, 2, 1)), [R, 32, 2, 2]))
    if MODE < 2:
        a0, a2 = tl.split(a)
        b1, b3 = tl.split(b)
        s = (((0.0 + a0) + (0.0 + b1)) + (0.0 + a2)) + (0.0 + b3)
    else:
        s = _fold(_fold(0.0 + x, R, 64), R, 32)
    return _lanes(s, R, ORDER % 2)


@triton.jit
def _dot_probe_kernel(x_ptr, out_ptr, rows, ORDER: tl.constexpr, BR: tl.constexpr):
    """Rows of x [rows, 128] (fp32) summed in ORDER: atom.engine.fused's probe of torch's order."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rv = r < rows
    x = tl.load(x_ptr + r.to(tl.int64)[:, None] * 128 + tl.arange(0, 128)[None, :], mask=rv[:, None], other=0.0)
    tl.store(out_ptr + r, _dot_torch(x, BR, ORDER), mask=rv)


@triton.jit
def _logsigmoid(x):
    return tl.minimum(x, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(x)))


@triton.jit
def _push(stack_ptr, top_ptr, counters, AT: tl.constexpr, ids, mask):
    """The masked lanes' ids pushed above the top read at launch, in lane order."""
    m32 = mask.to(tl.int32)
    base = tl.atomic_add(counters + AT, tl.sum(m32, axis=0))
    tl.store(stack_ptr + tl.load(top_ptr) + base + tl.cumsum(m32, axis=0) - 1, ids, mask=mask)


@triton.jit
def _score_into(r_ptr, at, k_ptr, bias_ptr, slot, feature, kept, dd, score_scale, initial_alpha_bias, inv_tau,
                D: tl.constexpr, R: tl.constexpr, KEY_BIAS: tl.constexpr, ORDER: tl.constexpr):
    """Each kept lane's score (its slot's key and key logit against the feature) added into R at `at`."""
    keys = tl.load(k_ptr + slot[:, None] * D + dd[None, :], mask=kept[:, None], other=0.0).to(tl.float32)
    score = _dot_torch(keys * feature[None, :], R, ORDER) * score_scale
    score = score + initial_alpha_bias
    if KEY_BIAS:
        score = score + tl.load(bias_ptr + slot, mask=kept, other=0.0)
    tl.atomic_add(r_ptr + at, _logsigmoid(score * inv_tau), mask=kept)


@triton.jit
def _step_kernel(k_ptr, v_ptr, pos_ptr, bias_ptr, holders_ptr, lists_ptr, r_ptr, slot_stack, slot_top, page_stack,
                 page_top, short_ptr, counters, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr,
                 positions_ptr, active_ptr, nk_ptr, nk_s0, nk_s1, nv_ptr, nv_s0, nv_s1, lg_ptr, lg_s0, lg_s1, f_ptr,
                 f_s0, f_s1, scratch_ptr, scratch_stride, store_rows_ptr, starts_ptr, starts_stride, base, slot_sink,
                 page_sink, cols,
                 score_scale, initial_alpha_bias, inv_tau, alpha_scale, alpha_offset, KV: tl.constexpr,
                 D: tl.constexpr, WINDOW: tl.constexpr, PAGE: tl.constexpr, LANES: tl.constexpr, KP: tl.constexpr,
                 BT: tl.constexpr, LT: tl.constexpr, DROP: tl.constexpr, GROW: tl.constexpr,
                 GATE_ONLY: tl.constexpr, KEY_BIAS: tl.constexpr, RAW: tl.constexpr, GROUP: tl.constexpr,
                 BITS: tl.constexpr, ORDER: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    b = i // KV
    h = i % KV
    row = tl.load(rows_ptr + i).to(tl.int64)
    trow = table_ptr + row * table_stride
    scr = scratch_ptr + i * scratch_stride
    if tl.load(active_ptr + i) != 0:
        length = tl.load(lengths_ptr + row)
        head = tl.load(heads_ptr + row)
        position = tl.load(positions_ptr + i)
        zero = length * 0
        first = zero
        stored = zero
        srow = row * 0
        has = zero > 0
        if GROUP:
            srow = tl.load(store_rows_ptr + i).to(tl.int64)
            has = srow >= 0
            srow = tl.where(has, srow, 0)
            stored = tl.where(has, tl.load(lengths_ptr + srow), 0)
            first = (stored + PAGE - 1) // PAGE
        span = (cols - first) * PAGE
        top_s = tl.load(slot_top)
        t = tl.arange(0, BT)

        # the queue's due bucket: its leading run of entries whose age is a multiple of the
        # window, read a tile at a time; the evicted drop their holds, the survivors are stashed
        nb = zero
        ev = zero
        s = zero
        j0 = zero
        go = length > 0
        while go:
            j = j0 + t
            on = j < length
            at = (head + j) % span
            loc = tl.load(trow + first + at // PAGE, mask=on, other=0).to(tl.int64) * PAGE + at % PAGE
            slot = tl.load(lists_ptr + loc, mask=on, other=0)
            pos = tl.load(pos_ptr + slot.to(tl.int64), mask=on, other=0)
            member = on & ((position - pos) % WINDOW == 0)
            run = tl.min(tl.where(member, BT, t), axis=0)
            due = t < run
            r = tl.load(r_ptr + loc, mask=due, other=0.0)
            evict = due & (r < LOG_HALF_F32)
            keep = due & (r >= LOG_HALF_F32)
            old = tl.atomic_add(holders_ptr + slot.to(tl.int64), tl.full([BT], -1, tl.int32), mask=evict)
            _push(slot_stack, slot_top, counters, SLOT_PUSH, slot, evict & (old == 1))
            k32 = keep.to(tl.int32)
            dest = s + tl.cumsum(k32, axis=0) - 1
            tl.store(scr + S_SLOT * KP + dest, slot, mask=keep)
            tl.store(scr + S_R * KP + dest, r.to(tl.int32, bitcast=True), mask=keep)
            s += tl.sum(k32, axis=0)
            ev += tl.sum(evict.to(tl.int32), axis=0)
            nb += run
            j0 += BT
            go = (run == BT) & (j0 < length)

        kept = zero
        if GROUP:
            if has:
                # a RefMem group lane: the store's due bucket (its range from the store's bucket
                # starts), through the lane's keep bits and R on its state pages (columns e // PAGE)
                srt = starts_ptr + (srow - base) * starts_stride
                key = (position - tl.load(srt + WINDOW + 1)) % WINDOW
                key = tl.where(key < 0, key + WINDOW, key)
                first_e = tl.load(srt + key)
                end_e = tl.load(srt + key + 1)
                stab = table_ptr + srow * table_stride
                shead = tl.load(heads_ptr + srow)
                for e0 in range(first_e, end_e, BT):
                    e = e0 + t
                    due = e < end_e
                    sat = (shead + e) % (cols * PAGE)
                    sloc = tl.load(stab + sat // PAGE, mask=due, other=0).to(tl.int64) * PAGE + sat % PAGE
                    sslot = tl.load(lists_ptr + sloc, mask=due, other=0)
                    epage = tl.load(trow + e // PAGE, mask=due, other=0).to(tl.int64)
                    eoff = e % PAGE
                    wloc = epage * PAGE + eoff // BITS
                    bit = eoff % BITS
                    word = tl.load(lists_ptr + wloc, mask=due, other=0)
                    held = due & (((word >> bit) & 1) != 0)
                    sr = tl.load(r_ptr + epage * PAGE + eoff, mask=held, other=0.0)
                    sev = held & (sr < LOG_HALF_F32)
                    skp = held & (sr >= LOG_HALF_F32)
                    tl.atomic_add(lists_ptr + wloc, -(tl.full([BT], 1, tl.int32) << bit), mask=sev)
                    old = tl.atomic_add(holders_ptr + sslot.to(tl.int64), tl.full([BT], -1, tl.int32), mask=sev)
                    _push(slot_stack, slot_top, counters, SLOT_PUSH, sslot, sev & (old == 1))
                    k32 = skp.to(tl.int32)
                    dest = kept + tl.cumsum(k32, axis=0) - 1
                    tl.store(scr + K_SLOT * KP + dest, sslot, mask=skp)
                    tl.store(scr + K_E * KP + dest, e, mask=skp)
                    kept += tl.sum(k32, axis=0)

        # list pages: the front's pages the bucket emptied serve the back first, the rest pushed
        # above the top, the back's others taken from below it
        qcols = cols - first
        d = tl.arange(0, DROP)
        lo = head // PAGE + d
        drop = lo < (head + nb) // PAGE
        dcol = first + lo % qcols
        dropped = tl.load(trow + dcol, mask=drop, other=0)
        ndrop = tl.sum(drop.to(tl.int32), axis=0)
        start = tl.where(length > 0, (head + length + PAGE - 1) // PAGE, head // PAGE)
        g = tl.arange(0, GROW)
        hi = start + g
        grow = hi <= (head + length + s) // PAGE
        ngrow = tl.sum(grow.to(tl.int32), axis=0)
        reuse = grow & (g < ndrop)
        reused = tl.load(trow + first + (head // PAGE + g) % qcols, mask=reuse, other=0)
        tl.debug_barrier()  # the bucket's reads and the reused pages' ids before the stacks and the table move
        _push(page_stack, page_top, counters, PAGE_PUSH, dropped, drop & (d >= ngrow))
        tl.store(trow + dcol, tl.zeros([DROP], tl.int32) + page_sink, mask=drop)
        pop = grow & ~reuse
        at_p = tl.load(page_top) - 1 - tl.atomic_add(counters + PAGE_POP, tl.sum(pop.to(tl.int32), axis=0)) - (g - ndrop)
        got = tl.load(page_stack + tl.maximum(at_p, 0), mask=pop & (at_p >= 0), other=0)
        got = tl.where(at_p >= 0, got, page_sink)
        if tl.sum((pop & (at_p < 0)).to(tl.int32), axis=0) > 0:
            tl.store(short_ptr, 1)
        tl.store(trow + first + hi % qcols, tl.where(reuse, reused, got), mask=grow)
        tl.debug_barrier()  # the back's pages before its writes

        # the survivors, then the new token, appended at the back
        for j1 in range(0, s, BT):
            j = j1 + t
            inj = j < s
            at = (head + length + j) % span
            loc = tl.load(trow + first + at // PAGE, mask=inj, other=0).to(tl.int64) * PAGE + at % PAGE
            tl.store(lists_ptr + loc, tl.load(scr + S_SLOT * KP + j, mask=inj, other=0), mask=inj)
            tl.store(r_ptr + loc, tl.load(scr + S_R * KP + j, mask=inj, other=0).to(tl.float32, bitcast=True),
                     mask=inj)
        at_s = top_s - 1 - tl.atomic_add(counters + SLOT_POP, 1)
        slot = tl.where(at_s >= 0, tl.load(slot_stack + tl.maximum(at_s, 0)), slot_sink).to(tl.int64)
        if at_s < 0:
            tl.store(short_ptr, 1)
        dd = tl.arange(0, D)
        new_k = tl.load(nk_ptr + b * nk_s0 + h * nk_s1 + dd)
        tl.store(k_ptr + slot * D + dd, new_k)
        tl.store(v_ptr + slot * D + dd, tl.load(nv_ptr + b * nv_s0 + h * nv_s1 + dd))
        tl.store(pos_ptr + slot, position)
        tl.store(holders_ptr + slot, 1)
        logit = tl.load(lg_ptr + b * lg_s0 + h * lg_s1)
        if RAW:  # the gate projection: sglang_atom.core.key_logit's tail in bfloat16
            gate = (logit.to(tl.float32) * alpha_scale).to(tl.bfloat16)
            if GATE_ONLY:
                logit = -((gate.to(tl.float32) - alpha_offset).to(tl.bfloat16).to(tl.float32))
            else:
                logit = -gate.to(tl.float32)
        logit = logit.to(tl.float32)
        if KEY_BIAS:
            tl.store(bias_ptr + slot, logit)
        at = (head + length + s) % span
        e_at = tl.load(trow + first + at // PAGE).to(tl.int64) * PAGE + at % PAGE
        tl.store(lists_ptr + e_at, slot.to(tl.int32))
        if GATE_ONLY:
            tl.store(r_ptr + e_at, _logsigmoid(tl.where(logit == 0.0, 1e-6, logit) * inv_tau))
        else:
            tl.store(r_ptr + e_at, 0.0)
        tl.store(lengths_ptr + row, length - ev + 1)
        tl.store(heads_ptr + row, (head + nb) % span)

        if not GATE_ONLY:
            # the scores of this step's boundary, added into R at production: the survivors where
            # they now sit, the store's kept entries, and the new token
            tl.debug_barrier()
            feature = tl.load(f_ptr + b * f_s0 + h * f_s1 + dd).to(tl.float32)
            lt = tl.arange(0, LT)
            # names of their own: a name bound before a Triton loop and rebound inside it is
            # carried through the loop and must keep its type and shape
            for js0 in range(0, s, LT):
                js = js0 + lt
                in_s = js < s
                at_q = (head + length + js) % span
                loc_s = tl.load(trow + first + at_q // PAGE, mask=in_s, other=0).to(tl.int64) * PAGE + at_q % PAGE
                sl_s = tl.load(scr + S_SLOT * KP + js, mask=in_s, other=0).to(tl.int64)
                _score_into(r_ptr, loc_s, k_ptr, bias_ptr, sl_s, feature, in_s, dd, score_scale, initial_alpha_bias,
                            inv_tau, D, LT, KEY_BIAS, ORDER)
            for jk0 in range(0, kept, LT):
                jk = jk0 + lt
                in_k = jk < kept
                e_k = tl.load(scr + K_E * KP + jk, mask=in_k, other=0)
                loc_k = tl.load(trow + e_k // PAGE, mask=in_k, other=0).to(tl.int64) * PAGE + e_k % PAGE
                sl_k = tl.load(scr + K_SLOT * KP + jk, mask=in_k, other=0).to(tl.int64)
                _score_into(r_ptr, loc_k, k_ptr, bias_ptr, sl_k, feature, in_k, dd, score_scale, initial_alpha_bias,
                            inv_tau, D, LT, KEY_BIAS, ORDER)
            one = tl.arange(0, 1)
            score = _dot_torch(tl.reshape(new_k.to(tl.float32) * feature, [1, D]), 1, ORDER) * score_scale
            score = score + initial_alpha_bias
            if KEY_BIAS:
                score = score + logit
            tl.atomic_add(r_ptr + e_at + one, _logsigmoid(score * inv_tau))


@triton.jit
def _settle(stack_ptr, top_ptr, counters, POP: tl.constexpr, PUSH: tl.constexpr, BLOCK: tl.constexpr):
    """The ids pushed above the top move down onto the ids taken below it; the top follows."""
    top0 = tl.load(top_ptr)
    base = top0 - tl.load(counters + POP).to(tl.int64)
    pushed = tl.load(counters + PUSH).to(tl.int64)
    j = tl.arange(0, BLOCK)
    for c in range(0, pushed, BLOCK):
        m = c + j < pushed
        ids = tl.load(stack_ptr + top0 + c + j, mask=m, other=0)
        tl.debug_barrier()  # a block's reads before its writes (they overlap when fewer were taken)
        tl.store(stack_ptr + base + c + j, ids, mask=m & (base + c + j >= 0))
        tl.debug_barrier()
    tl.store(top_ptr, base + pushed)
    tl.store(counters + POP, 0)
    tl.store(counters + PUSH, 0)


@triton.jit
def _settle_kernel(slot_stack, slot_top, page_stack, page_top, counters, BLOCK: tl.constexpr):
    _settle(slot_stack, slot_top, counters, SLOT_POP, SLOT_PUSH, BLOCK)
    _settle(page_stack, page_top, counters, PAGE_POP, PAGE_PUSH, BLOCK)


@triton.jit
def _online(s, v, m_i, l_i, acc):
    """One tile of an online softmax on bf16 tensor cores: s [R, T] fp32 (masked scores
    -inf), v [T, D] bf16. The probabilities' mass sums in fp32; P V takes them as two
    bf16 parts (hi + lo), so the product is about fp32-accurate, below FA3's error from
    rounding P to bf16 once."""
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    empty = m_new == float("-inf")
    alpha = tl.where(empty, 1.0, tl.exp(m_i - m_new))
    p = tl.where(empty[:, None], 0.0, tl.exp(s - m_new[:, None]))
    l_i = l_i * alpha + tl.sum(p, axis=1)
    hi = p.to(tl.bfloat16)
    lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
    acc = acc * alpha[:, None] + tl.dot(hi, v) + tl.dot(lo, v)
    return m_new, l_i, acc


@triton.jit
def _store_part(acc, m_i, l_i, acc_ptr, top_ptr, mass_ptr, part, mvalid, d, D: tl.constexpr):
    """A split's unnormalised output, max score and mass at parts `part`."""
    tl.store(acc_ptr + part[:, None] * D + d[None, :], acc, mask=mvalid[:, None])
    tl.store(top_ptr + part, m_i, mask=mvalid)
    tl.store(mass_ptr + part, l_i, mask=mvalid)


@triton.jit
def _queue_pass(i, k, q_ptr, k_ptr, v_ptr, lists_ptr, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr, first,
                cols, acc_ptr, top_ptr, mass_ptr, scale, GQA: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                NSPLIT: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr, RP: tl.constexpr):
    """Split k of row i's queue (its columns from `first`), read in place, into part k."""
    row = tl.load(rows_ptr + i).to(tl.int64)
    length = tl.load(lengths_ptr + row)
    head = tl.load(heads_ptr + row)
    span = (cols - first) * PAGE
    chunk = tl.cdiv(tl.cdiv(length, NSPLIT), TILE) * TILE
    lo = k * chunk
    hi = tl.minimum(length, lo + chunk)
    r = tl.arange(0, RP)
    rv = r < GQA
    d = tl.arange(0, D)
    t = tl.arange(0, TILE)
    q = tl.load(q_ptr + (i * GQA + r)[:, None] * D + d[None, :], mask=rv[:, None], other=0.0)
    m_i = tl.full([RP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([RP], dtype=tl.float32)
    acc = tl.zeros([RP, D], dtype=tl.float32)
    for e0 in range(lo, hi, TILE):
        e = e0 + t
        ev = e < hi
        at = (head + e) % span
        page = tl.load(table_ptr + row * table_stride + first + at // PAGE, mask=ev, other=0).to(tl.int64)
        slot = tl.load(lists_ptr + page * PAGE + at % PAGE, mask=ev, other=0).to(tl.int64)
        kt = tl.load(k_ptr + slot[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        vt = tl.load(v_ptr + slot[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)) * scale
        s = tl.where(ev[None, :], s, float("-inf"))
        m_i, l_i, acc = _online(s, vt, m_i, l_i, acc)
    _store_part(acc, m_i, l_i, acc_ptr, top_ptr, mass_ptr, (i * STRIDE + k) * GQA + r, rv, d, D)


@triton.jit
def _store_pass(i, k, q_ptr, k_ptr, v_ptr, lists_ptr, r_ptr, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr,
                lane_group_ptr, leader_ptr, count_ptr, members_ptr, lanes, cols, acc_ptr, top_ptr, mass_ptr, scale,
                KV: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, PART0: tl.constexpr,
                SSPLIT: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr, GM: tl.constexpr,
                KEEP_BITS: tl.constexpr, BITS: tl.constexpr, PIECE: tl.constexpr):
    """Split k of the store of row i's lane and head, when the lane leads a group, read
    once for GM of the group's lanes at a time (their GQA query heads stacked: GM * GQA
    rows of one dot), into each lane's part PART0 + k: each lane's scores masked by its
    keep bits (on its state pages) or, one-shot, by the store's own R. A tile's keep
    bits are read a piece of PIECE entries at a time (a piece lies on one state page):
    per row its page and the two words the piece spans, joined into one word whose bit j
    is the piece's entry j (atom.engine.fused.keep_bits, its torch twin)."""
    d = tl.arange(0, D)
    t = tl.arange(0, TILE)
    b = i // KV
    h = i % KV
    lead = (tl.load(leader_ptr + b) != 0) & (k < SSPLIT)
    srow = tl.where(lead, tl.load(lane_group_ptr + b), 0).to(tl.int64) * KV + h
    stored = tl.where(lead, tl.load(lengths_ptr + srow), 0)
    shead = tl.load(heads_ptr + srow)
    chunk = tl.cdiv(tl.cdiv(stored, SSPLIT), TILE) * TILE
    lo = k * chunk
    hi = tl.minimum(stored, lo + chunk)
    cnt = tl.where(lead, tl.load(count_ptr + b), 0)
    R: tl.constexpr = GM * GQA
    r = tl.arange(0, R)
    for m0 in range(0, cnt, GM):
        mi = m0 + r // GQA
        mvalid = mi < cnt
        lane = tl.load(members_ptr + b * lanes + mi, mask=mvalid, other=0).to(tl.int64)
        brow = lane * KV + h
        lane_row = tl.load(rows_ptr + brow, mask=mvalid, other=0).to(tl.int64)
        q = tl.load(q_ptr + (brow * GQA + r % GQA)[:, None] * D + d[None, :], mask=mvalid[:, None], other=0.0)
        m_i = tl.full([R], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, D], dtype=tl.float32)
        for e0 in range(lo, hi, TILE):
            e = e0 + t
            ev = e < hi
            sat = (shead + e) % (cols * PAGE)
            sloc = tl.load(table_ptr + srow * table_stride + sat // PAGE, mask=ev, other=0).to(tl.int64) * PAGE \
                + sat % PAGE
            slot = tl.load(lists_ptr + sloc, mask=ev, other=0).to(tl.int64)
            kt = tl.load(k_ptr + slot[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
            vt = tl.load(v_ptr + slot[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
            s = tl.dot(q, tl.trans(kt)) * scale
            inside = mvalid[:, None] & ev[None, :]
            if KEEP_BITS:
                kbits = tl.zeros([R, TILE], dtype=tl.int32)
                for kk in tl.static_range(TILE // PIECE):
                    po = e0 + kk * PIECE
                    pon = mvalid & (po < hi)
                    ppage = tl.load(table_ptr + lane_row * table_stride + po // PAGE, mask=pon, other=0).to(tl.int64)
                    pw = (po % PAGE) // BITS
                    pb = (po % PAGE) % BITS
                    w_lo = tl.load(lists_ptr + ppage * PAGE + pw, mask=pon, other=0)
                    w_hi = tl.load(lists_ptr + ppage * PAGE + pw + 1, mask=pon & (pw + 1 <= (PAGE - 1) // BITS),
                                   other=0)
                    kbits = tl.where((t // PIECE == kk)[None, :], ((w_lo >> pb) | (w_hi << (BITS - pb)))[:, None],
                                     kbits)
                seen = inside & (((kbits >> (t % PIECE)[None, :]) & 1) != 0)
            else:
                seen = inside & (tl.load(r_ptr + sloc, mask=ev, other=float("-inf")) >= LOG_HALF_F32)[None, :]
            s = tl.where(seen, s, float("-inf"))
            m_i, l_i, acc = _online(s, vt, m_i, l_i, acc)
        _store_part(acc, m_i, l_i, acc_ptr, top_ptr, mass_ptr, (brow * STRIDE + PART0 + k) * GQA + r % GQA, mvalid,
                    d, D)


@triton.jit
def _empty_store_parts(i, mass_ptr, PART0: tl.constexpr, GQA: tl.constexpr, SSPLIT: tl.constexpr,
                       STRIDE: tl.constexpr, RP: tl.constexpr):
    """Row i's store parts PART0 .. PART0 + SSPLIT - 1 empty (its lane is in no group)."""
    r = tl.arange(0, RP)
    sp = tl.arange(0, SSPLIT)
    tl.store(mass_ptr + (i * STRIDE + PART0 + sp[:, None]) * GQA + r[None, :], tl.zeros([SSPLIT, RP], tl.float32),
             mask=(r < GQA)[None, :])


@triton.jit
def _attend_kernel(q_ptr, k_ptr, v_ptr, lists_ptr, r_ptr, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr,
                   store_rows_ptr, lane_group_ptr, leader_ptr, count_ptr, members_ptr, lanes, cols, acc_ptr, top_ptr,
                   mass_ptr, scale, KV: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                   NSPLIT: tl.constexpr, SSPLIT: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr,
                   GM: tl.constexpr, RP: tl.constexpr, GROUP: tl.constexpr, KEEP_BITS: tl.constexpr,
                   BITS: tl.constexpr, PIECE: tl.constexpr):
    """Program (p, split, 0): split k of a row's queue, the programs ordered so that the
    lanes' rows of one KV head run back to back (row i = (p mod lanes) KV + p div lanes);
    with GROUP, a row in no group writes its empty store parts. Program (row, split, 1)
    (GROUP): the store pass of the row's lane and head when the lane leads a group."""
    k = tl.program_id(1)
    if tl.program_id(2) == 0:
        p = tl.program_id(0)
        i = ((p % lanes) * KV + p // lanes).to(tl.int64)
        first = k * 0
        if GROUP:
            if KEEP_BITS:
                srow = tl.load(store_rows_ptr + i)
                first = tl.where(srow >= 0, tl.cdiv(tl.load(lengths_ptr + tl.maximum(srow, 0)), PAGE), 0)
        if k < NSPLIT:
            _queue_pass(i, k, q_ptr, k_ptr, v_ptr, lists_ptr, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr,
                        first, cols, acc_ptr, top_ptr, mass_ptr, scale, GQA, D, PAGE, NSPLIT, STRIDE, TILE, RP)
        if GROUP:
            if k == 0:
                if tl.load(lane_group_ptr + i // KV) < 0:
                    _empty_store_parts(i, mass_ptr, NSPLIT, GQA, SSPLIT, STRIDE, RP)
    else:
        _store_pass(tl.program_id(0).to(tl.int64), k, q_ptr, k_ptr, v_ptr, lists_ptr, r_ptr, table_ptr, table_stride,
                    lengths_ptr, heads_ptr, rows_ptr, lane_group_ptr, leader_ptr, count_ptr, members_ptr, lanes, cols,
                    acc_ptr, top_ptr, mass_ptr, scale, KV, GQA, D, PAGE, NSPLIT, SSPLIT, STRIDE, TILE, GM, KEEP_BITS,
                    BITS, PIECE)


@triton.jit
def _dense_group_pass(i, k, q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, leader_ptr, count_ptr,
                      members_ptr, lanes, acc_ptr, top_ptr, mass_ptr, scale, KV: tl.constexpr, GQA: tl.constexpr,
                      D: tl.constexpr, SSPLIT: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr,
                      GM: tl.constexpr):
    """Split k of the group's shared prefix (the leader's row's first `shared` positions;
    K and V of token t, head h at row t * KV + h), read once for its lanes."""
    d = tl.arange(0, D)
    t = tl.arange(0, TILE)
    b = i // KV
    h = i % KV
    lead = (tl.load(leader_ptr + b) != 0) & (k < SSPLIT)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    stored = tl.where(lead, tl.load(shared_ptr + slot), 0)
    chunk = tl.cdiv(tl.cdiv(stored, SSPLIT), TILE) * TILE
    lo = k * chunk
    hi = tl.minimum(stored, lo + chunk)
    cnt = tl.where(lead, tl.load(count_ptr + b), 0)
    R: tl.constexpr = GM * GQA
    r = tl.arange(0, R)
    for m0 in range(0, cnt, GM):
        mi = m0 + r // GQA
        mvalid = mi < cnt
        lane = tl.load(members_ptr + b * lanes + mi, mask=mvalid, other=0).to(tl.int64)
        brow = lane * KV + h
        q = tl.load(q_ptr + (brow * GQA + r % GQA)[:, None] * D + d[None, :], mask=mvalid[:, None], other=0.0)
        m_i = tl.full([R], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, D], dtype=tl.float32)
        for e0 in range(lo, hi, TILE):
            e = e0 + t
            ev = e < hi
            row = tl.load(rtt_ptr + slot * rtt_stride + e, mask=ev, other=0).to(tl.int64) * KV + h
            kt = tl.load(k_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
            vt = tl.load(v_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
            s = tl.dot(q, tl.trans(kt)) * scale
            s = tl.where(mvalid[:, None] & ev[None, :], s, float("-inf"))
            m_i, l_i, acc = _online(s, vt, m_i, l_i, acc)
        _store_part(acc, m_i, l_i, acc_ptr, top_ptr, mass_ptr, (brow * STRIDE + k) * GQA + r % GQA, mvalid, d, D)


@triton.jit
def _dense_own_pass(i, k, q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, seq_lens_ptr, acc_ptr,
                    top_ptr, mass_ptr, scale, KV: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr,
                    SSPLIT: tl.constexpr, NSPLIT: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr,
                    RP: tl.constexpr):
    """Split k of row i's own positions, from its shared prefix's end to its length."""
    d = tl.arange(0, D)
    t = tl.arange(0, TILE)
    r = tl.arange(0, RP)
    rv = r < GQA
    lane = i // KV
    h = i % KV
    slot = tl.load(slots_ptr + lane).to(tl.int64)
    first = tl.load(shared_ptr + slot)
    length = tl.load(seq_lens_ptr + lane) - first
    chunk = tl.cdiv(tl.cdiv(length, NSPLIT), TILE) * TILE
    lo = k * chunk
    hi = tl.minimum(length, lo + chunk)
    q = tl.load(q_ptr + (i * GQA + r)[:, None] * D + d[None, :], mask=rv[:, None], other=0.0)
    m_i = tl.full([RP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([RP], dtype=tl.float32)
    acc = tl.zeros([RP, D], dtype=tl.float32)
    for e0 in range(lo, hi, TILE):
        e = e0 + t
        ev = e < hi
        row = tl.load(rtt_ptr + slot * rtt_stride + first + e, mask=ev, other=0).to(tl.int64) * KV + h
        kt = tl.load(k_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        vt = tl.load(v_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)) * scale
        s = tl.where(ev[None, :], s, float("-inf"))
        m_i, l_i, acc = _online(s, vt, m_i, l_i, acc)
    _store_part(acc, m_i, l_i, acc_ptr, top_ptr, mass_ptr, (i * STRIDE + SSPLIT + k) * GQA + r, rv, d, D)


@triton.jit
def _attend_dense_once_kernel(q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, seq_lens_ptr, leader_ptr,
                              count_ptr, members_ptr, lanes, acc_ptr, top_ptr, mass_ptr, scale, KV: tl.constexpr,
                              GQA: tl.constexpr, D: tl.constexpr, SSPLIT: tl.constexpr, NSPLIT: tl.constexpr,
                              TILE: tl.constexpr, GM: tl.constexpr, RP: tl.constexpr):
    """Dense read once, one launch: program (row, split, 0) the group's shared-prefix pass
    when the row's lane leads a group; program (row, split, 1) the row's own positions,
    and for a row with no shared prefix (a lane in no group counts no lanes) its empty
    store parts."""
    i = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    STRIDE: tl.constexpr = SSPLIT + NSPLIT
    if tl.program_id(2) == 0:
        _dense_group_pass(i, k, q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, leader_ptr, count_ptr,
                          members_ptr, lanes, acc_ptr, top_ptr, mass_ptr, scale, KV, GQA, D, SSPLIT, STRIDE, TILE, GM)
    else:
        if k < NSPLIT:
            _dense_own_pass(i, k, q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, seq_lens_ptr,
                            acc_ptr, top_ptr, mass_ptr, scale, KV, GQA, D, SSPLIT, NSPLIT, STRIDE, TILE, RP)
        if k == 0:
            if tl.load(count_ptr + i // KV) == 0:
                _empty_store_parts(i, mass_ptr, 0, GQA, SSPLIT, STRIDE, RP)


@triton.jit
def _merge_kernel(acc_ptr, top_ptr, mass_ptr, out_ptr, slot_stack, slot_top, page_stack, page_top, counters,
                  STRIDE: tl.constexpr, PARTS: tl.constexpr, PP: tl.constexpr, GQA: tl.constexpr, GP: tl.constexpr,
                  D: tl.constexpr, SETTLE: tl.constexpr, BLOCK: tl.constexpr):
    """A row's first PARTS parts (of STRIDE; PP a power of two at least PARTS) merged by
    log-sum-exp in fp32 (an empty part, mass 0, ignored; a row with none reads zeros);
    program 0 then settles the stacks."""
    i = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, PP)
    g = tl.arange(0, GP)
    gv = g < GQA
    d = tl.arange(0, D)
    at = (i * STRIDE + p)[:, None] * GQA + g[None, :]
    inside = (p < PARTS)[:, None] & gv[None, :]
    top = tl.load(top_ptr + at, mask=inside, other=float("-inf"))
    mass = tl.load(mass_ptr + at, mask=inside, other=0.0)
    peak = tl.max(tl.where(mass > 0, top, float("-inf")), axis=0)
    weight = tl.where(mass > 0, tl.exp(top - peak[None, :]), 0.0)
    den = tl.sum(mass * weight, axis=0)
    num = tl.zeros([GP, D], dtype=tl.float32)
    for part in tl.static_range(PARTS):
        w = tl.sum(tl.where(p[:, None] == part, weight, 0.0), axis=0)
        a = tl.load(acc_ptr + ((i * STRIDE + part) * GQA + g)[:, None] * D + d[None, :],
                    mask=gv[:, None] & (w[:, None] > 0), other=0.0)
        num += a * w[:, None]
    out = num / tl.where(den > 0, den, 1.0)[:, None]
    tl.store(out_ptr + (i * GQA + g)[:, None] * D + d[None, :], out.to(out_ptr.dtype.element_ty), mask=gv[:, None])
    if SETTLE:
        if i == 0:
            _settle(slot_stack, slot_top, counters, SLOT_POP, SLOT_PUSH, BLOCK)
            _settle(page_stack, page_top, counters, PAGE_POP, PAGE_PUSH, BLOCK)


@triton.jit
def _rms_norm_kernel(x_ptr, x_stride, w_ptr, out_ptr, out_stride, eps, inv_n, N: tl.constexpr, BW: tl.constexpr,
                     NJ: tl.constexpr, NP: tl.constexpr):
    """One token: x [N] (bf16) -> weight * bf16(x * rsqrt(mean(x^2) + eps)), each op
    rounded as torch rounds it; mean(x^2) summed as torch's CUDA mean sums a contiguous
    fp32 row of N: lane j < BW adds its float4s j, j + BW, ... in order (each component
    from 0), the four components in order, then the BW lanes fold in halves."""
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BW)
    c = tl.arange(0, 4)
    acc = tl.zeros([BW, 4], dtype=tl.float32)
    for kk in tl.static_range(NJ):
        vec = kk * BW + j
        x = tl.load(x_ptr + t * x_stride + (vec * 4)[:, None] + c[None, :], mask=(vec < N // 4)[:, None],
                    other=0.0).to(tl.float32)
        acc = acc + x * x
    a, b = tl.split(tl.reshape(acc, [BW, 2, 2]))
    a0, a2 = tl.split(a)
    b1, b3 = tl.split(b)
    s = tl.reshape(((a0 + b1) + a2) + b3, [1, BW])
    H: tl.constexpr = BW // 2
    if H >= 256:
        s = _fold(s, 1, 256)
    if H >= 128:
        s = _fold(s, 1, 128)
    if H >= 64:
        s = _fold(s, 1, 64)
    if H >= 32:
        s = _fold(s, 1, 32)
    s = _fold(s, 1, 16)
    s = _fold(s, 1, 8)
    s = _fold(s, 1, 4)
    s = _fold(s, 1, 2)
    s = _fold(s, 1, 1)
    mean = tl.sum(s, axis=1) * inv_n  # one element; torch's factor, float32(1 / N)
    inv = libdevice.rsqrt(mean + eps)
    n = tl.arange(0, NP)
    nm = n < N
    x = tl.load(x_ptr + t * x_stride + n, mask=nm, other=0.0).to(tl.float32)
    h = (x * inv).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + n, mask=nm, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * out_stride + n, (w * h).to(tl.bfloat16), mask=nm)


@triton.jit
def _score(keys, f_ptr, at, mask, kb, score_scale, initial_alpha_bias, inv_tau, d, big, R: tl.constexpr,
           KEY_BIAS: tl.constexpr, BIG: tl.constexpr, SMALL: tl.constexpr):
    """The log-sigmoid of keys [R, D] scored against the decision features at offsets
    `at` of f_ptr, each op as torch's on CUDA; the sum in order BIG where `big` (the
    reference's sum had 16 rows or more), else SMALL."""
    feat = tl.load(f_ptr + at[:, None] + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    x = keys * feat
    if BIG == SMALL:
        dot = _dot_torch(x, R, BIG)
    else:
        dot = tl.where(big, _dot_torch(x, R, BIG), _dot_torch(x, R, SMALL))
    score = dot * score_scale
    score = score + initial_alpha_bias
    if KEY_BIAS:
        score = score + kb
    return _logsigmoid(score * inv_tau)


@triton.jit
def _chunk_state_kernel(k_ptr, k_s0, k_s1, f_ptr, f_s0, f_s1, kb_ptr, kb_s0, kb_s1, death_ptr, r_ptr, chunk, rows,
                        score_scale, initial_alpha_bias, inv_tau, WINDOW: tl.constexpr, D: tl.constexpr,
                        BT: tl.constexpr, KEY_BIAS: tl.constexpr, NEVER: tl.constexpr, BIG: tl.constexpr,
                        SMALL: tl.constexpr):
    """atom.engine.state.compute_multi_window_inference_state (whole rows, not gate-only)
    for BT tokens of a row: each crossing inside the chunk in order, then the pending
    score; crossing j's sum covers `rows` x (chunk - (j + 1) window) tokens, the pending
    one rows x chunk."""
    i = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1) * BT + tl.arange(0, BT)
    valid = tok < chunk
    d = tl.arange(0, D)
    keys = tl.load(k_ptr + i * k_s0 + tok[:, None] * k_s1 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    kb = tl.load(kb_ptr + i * kb_s0 + tok * kb_s1, mask=valid, other=0.0).to(tl.float32)
    current = tl.zeros([BT], dtype=tl.float32)
    death = tl.full([BT], NEVER, dtype=tl.int64)
    for j in range(0, (chunk - 1) // WINDOW):
        applies = valid & (tok + (j + 1) * WINDOW <= chunk - 1)
        big = rows * (chunk - (j + 1) * WINDOW) >= 16
        crossing = _score(keys, f_ptr + i * f_s0, (tok + j * WINDOW).to(tl.int64) * f_s1, applies, kb, score_scale,
                          initial_alpha_bias, inv_tau, d, big, BT, KEY_BIAS, BIG, SMALL)
        current = tl.where(applies, tl.where(j == 0, crossing, current + crossing), current)
        dies = applies & (current < LOG_HALF_F32) & (death == NEVER)
        death = tl.where(dies, (tok + (j + 1) * WINDOW).to(tl.int64), death)
    pending = tok + (chunk - 1 - tok) // WINDOW * WINDOW
    delta = _score(keys, f_ptr + i * f_s0, pending.to(tl.int64) * f_s1, valid, kb, score_scale, initial_alpha_bias,
                   inv_tau, d, rows * chunk >= 16, BT, KEY_BIAS, BIG, SMALL)
    tl.store(death_ptr + i * chunk + tok, death, mask=valid)
    tl.store(r_ptr + i * chunk + tok, current + delta, mask=valid)


@triton.jit
def _carry_kernel(k_ptr, k_s0, k_s1, f_ptr, f_s0, f_s1, kb_ptr, kb_s0, kb_s1, r_in_ptr, pos_ptr, pos_s0, death_ptr,
                  r_ptr, tokens, start, chunk, span, rows, score_scale, initial_alpha_bias, inv_tau, WINDOW: tl.constexpr,
                  D: tl.constexpr, BT: tl.constexpr, KEY_BIAS: tl.constexpr, NEVER: tl.constexpr,
                  BIG: tl.constexpr, SMALL: tl.constexpr):
    """atom.engine.state.advance_multi_window_carried_state (not gate-only) for BT tokens
    of a row in memory: at each boundary of the chunk it meets, the enforcement, then
    that boundary's score; the reference sums a slice of `span` tokens at a time, so a
    token's sums cover rows x its slice's length."""
    i = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1) * BT + tl.arange(0, BT)
    valid = tok < tokens
    d = tl.arange(0, D)
    keys = tl.load(k_ptr + i * k_s0 + tok[:, None] * k_s1 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    kb = tl.load(kb_ptr + i * kb_s0 + tok * kb_s1, mask=valid, other=0.0).to(tl.float32)
    current = tl.load(r_in_ptr + i * tokens + tok, mask=valid, other=0.0)
    first = (tl.load(pos_ptr + i * pos_s0 + tok, mask=valid, other=0) - start) % WINDOW
    first = tl.where(first < 0, first + WINDOW, first)  # torch.remainder's sign
    death = tl.full([BT], NEVER, dtype=tl.int64)
    big = rows * tl.minimum(span, tokens - tok // span * span) >= 16
    for j in range(0, tl.cdiv(chunk, WINDOW)):
        boundary = first + j * WINDOW
        meets = valid & (boundary < chunk)
        dies = meets & (current < LOG_HALF_F32) & (death == NEVER)
        death = tl.where(dies, (boundary + start).to(tl.int64), death)
        boundary = tl.minimum(boundary, chunk - 1)
        delta = _score(keys, f_ptr + i * f_s0, boundary.to(tl.int64) * f_s1, meets, kb, score_scale,
                       initial_alpha_bias, inv_tau, d, big, BT, KEY_BIAS, BIG, SMALL)
        current = tl.where(meets, current + delta, current)
    tl.store(death_ptr + i * tokens + tok, death, mask=valid)
    tl.store(r_ptr + i * tokens + tok, current, mask=valid)
