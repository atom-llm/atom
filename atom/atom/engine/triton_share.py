# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the dense arm's read-once decode attention (atom.engine.share's
contracts; SGLang's token pool and token rows, nothing evicted), each row read up
to its length on the device: one launch for any lengths, safe to capture. A
group leader's shared prefix (its row's first positions) is read once for its
group's lanes (one program per (lane, KV head, split), only the leader working,
GM lanes' GQA query heads stacked in one dot); one program per (row, split)
reads the row's own positions past it. Each part keeps an online softmax in fp32
(scores from bf16 dots accumulated in fp32, the probabilities times V in fp32)
and writes its unnormalised output, max score and mass per split;
atom.engine.share.merge combines the splits of both parts and rounds once.
"""

import triton
import triton.language as tl

from atom.engine.share import NSPLIT, merge

TILE = 64  # positions per attention tile
GM = 16  # a group's lanes per pass over its shared prefix


@triton.jit
def _online(s, v, m_i, l_i, acc):
    """One tile of an online softmax: s [R, T] fp32 (masked scores -inf), v [T, D]."""
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    empty = m_new == float("-inf")
    alpha = tl.where(empty, 1.0, tl.exp(m_i - m_new))
    p = tl.where(empty[:, None], 0.0, tl.exp(s - m_new[:, None]))
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee")
    return m_new, l_i, acc


# ---------------------------------------------------------------- dense (no eviction)


@triton.jit
def _dense_shared_kernel(q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, leader_ptr, count_ptr,
                         members_ptr, lanes, acc_ptr, top_ptr, mass_ptr, scale, KV: tl.constexpr, GQA: tl.constexpr,
                         D: tl.constexpr, NSPLIT: tl.constexpr, TILE: tl.constexpr, GM: tl.constexpr):
    """A group leader's shared prefix (its token row's first `shared` positions) read
    once for its group's lanes; K and V of token t, head h at row t * KV + h."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    k = tl.program_id(2)
    lead = tl.load(leader_ptr + b) != 0
    slot = tl.load(slots_ptr + b).to(tl.int64)
    stored = tl.where(lead, tl.load(shared_ptr + slot), 0)
    chunk = tl.cdiv(tl.cdiv(stored, NSPLIT), TILE) * TILE
    lo = k * chunk
    hi = tl.minimum(stored, lo + chunk)
    cnt = tl.where(lead, tl.load(count_ptr + b), 0)
    R: tl.constexpr = GM * GQA
    r = tl.arange(0, R)
    d = tl.arange(0, D)
    t = tl.arange(0, TILE)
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
        part = (brow * (2 * NSPLIT) + k) * GQA + r % GQA
        tl.store(acc_ptr + part[:, None] * D + d[None, :], acc, mask=mvalid[:, None])
        tl.store(top_ptr + part, m_i, mask=mvalid)
        tl.store(mass_ptr + part, l_i, mask=mvalid)


@triton.jit
def _dense_private_kernel(q_ptr, k_ptr, v_ptr, rtt_ptr, rtt_stride, slots_ptr, shared_ptr, seq_lens_ptr, acc_ptr,
                          top_ptr, mass_ptr, scale, KV: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr,
                          NSPLIT: tl.constexpr, TILE: tl.constexpr, RP: tl.constexpr):
    """A row's own positions, from its shared prefix's end to its length."""
    i = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    lane = i // KV
    h = i % KV
    slot = tl.load(slots_ptr + lane).to(tl.int64)
    first = tl.load(shared_ptr + slot)
    length = tl.load(seq_lens_ptr + lane) - first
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
        row = tl.load(rtt_ptr + slot * rtt_stride + first + e, mask=ev, other=0).to(tl.int64) * KV + h
        kt = tl.load(k_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        vt = tl.load(v_ptr + row[:, None] * D + d[None, :], mask=ev[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)) * scale
        s = tl.where(ev[None, :], s, float("-inf"))
        m_i, l_i, acc = _online(s, vt, m_i, l_i, acc)
    part = (i * (2 * NSPLIT) + NSPLIT + k) * GQA + r
    tl.store(acc_ptr + part[:, None] * D + d[None, :], acc, mask=rv[:, None])
    tl.store(top_ptr + part, m_i, mask=rv)
    tl.store(mass_ptr + part, l_i, mask=rv)


def attend_dense_triton(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared, plan, buffers, scale: float):
    """atom.engine.share.attend_dense's result read once: q [B * kv_heads, gqa, head_dim],
    k_buffer [tokens, kv_heads, head_dim] one layer's, slots [B] the lanes' request
    slots, shared [request slots] each one's shared prefix length, plan (leader, count,
    members) the lanes' groups by atom.engine.share.dense_keys."""
    leader, count, members = plan
    n, gqa, head_dim = q.shape
    lanes, kv = slots.numel(), k_buffer.size(1)
    assert q.is_contiguous() and k_buffer.is_contiguous() and gqa & (gqa - 1) == 0 and gqa <= 16
    assert members.stride(0) == lanes and req_to_token.stride(1) == 1 and n == lanes * kv
    acc, top, mass = (t[:n] for t in buffers)
    mass[:, :NSPLIT].zero_()
    _dense_shared_kernel[(lanes, kv, NSPLIT)](
        q, k_buffer, v_buffer, req_to_token, req_to_token.stride(0), slots, shared, leader, count, members, lanes,
        acc, top, mass, scale, KV=kv, GQA=gqa, D=head_dim, NSPLIT=NSPLIT, TILE=TILE, GM=GM, num_warps=8)
    _dense_private_kernel[(n, NSPLIT)](
        q, k_buffer, v_buffer, req_to_token, req_to_token.stride(0), slots, shared, seq_lens, acc, top, mass, scale,
        KV=kv, GQA=gqa, D=head_dim, NSPLIT=NSPLIT, TILE=TILE, RP=16, num_warps=4)
    return merge(acc, top, mass, q.dtype)
