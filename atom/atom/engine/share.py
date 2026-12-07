# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt sharing on the pool, and a group's prompt as one store read once per decode step.

Rows forked from one memory (atom.engine.decode.fork_rows) hold its slots, each
row with its own queue and R. A group (a prompt's checkpoint and the requests
forked from it) can instead hold the prompt group-major: the checkpoint's rows
stay as the group's store (static, in bucket order for the prompt's end `cut`),
and each member lane's row keeps its own state over the store beside a queue of
its own tokens:

- RefMem: per store entry a keep bit and the lane's R, on state pages in the
  lane's first table columns (R in the page's R, the keep bits in its first
  words, BITS to a word). The store keeps the start of each of its buckets
  (`store_starts`, taken while it holds its slots: an entry no lane keeps may
  have its slot reused later), so a lane's step finds its due bucket at once and
  enforces and scores it through its bits and R (atom.engine.decode): its
  decisions are its own, bit for bit those of a private copy.
- One-shot: no state on the store. Its decisions are key-only and the same for
  every sample: the store's entries kept for good (R at least log 1/2) are the
  group's, and the doomed entries of the prompt's last window (R below log 1/2,
  their first crossing still ahead) sit in each lane's queue, where its own step
  evicts them.

A lane converts after its prompt's extend (`convert`, from a plain fork) and
goes back to a plain queue before any later extend (`materialize`); its slots'
holds are unchanged by either. A decode step reads each store once for its
group's lanes, each through its bits (RefMem) or the store's own R (one-shot),
and each lane's queue on its own; the parts merge by log-sum-exp.

Here: private copies (the reference sharing is checked against), dropping a
store's holds or pages, the conversions, a lane's whole memory, the attention in
torch (the reference; atom.engine.fused holds the kernels), a decode batch's
groups (each group's first lane leads it), and the merge of partial attentions
(each over a part of a row's keys: unnormalised output, max score and softmax
mass).
"""

import torch

from atom.engine.decode import BITS, held_columns, lay_out, listed, locate
from atom.engine.pool import PagePool
from atom.engine.state import LOG_HALF

NSPLIT = 16  # splits of a row's own positions, in the dense kernels' partial attentions


def parts(rows: int, gqa: int, head_dim: int, device) -> tuple:
    """Buffers for the dense kernels' partial attentions of `rows` rows (the shared prefix's
    splits, then the row's own): unnormalised outputs, max scores, masses."""
    acc = torch.zeros((rows, 2 * NSPLIT, gqa, head_dim), dtype=torch.float32, device=device)
    return acc, torch.zeros(acc.shape[:-1], dtype=torch.float32, device=device), torch.zeros(acc.shape[:-1], device=device)


def private_copy(pool: PagePool, table, lengths, heads, rows):
    """The rows' entries move to fresh slots holding the same tokens (K, V, position,
    key logit), R unchanged; each old slot one holder less."""
    tab, slot, _, live, _ = listed(pool, table, lengths, heads, rows)
    entry = torch.arange(slot.size(1), device=slot.device).expand_as(slot)
    page, off = locate(tab, heads[rows].long(), entry, pool.page_size)
    fresh = pool.slots.take(live).long()
    old = slot.long()
    for t in (pool.k, pool.v, pool.pos) + ((pool.bias,) if pool.bias is not None else ()):
        t[fresh] = t[old]
    pool.holders[fresh] = live.to(torch.int32)
    pool.lists[torch.where(live, page, pool.sink), off] = fresh.to(pool.lists.dtype)
    pool.release(old, live)


def release_holds(pool: PagePool, table, lengths, heads, rows):
    """The rows keep their queues (a store) but no longer hold their slots."""
    _, slot, _, live, _ = listed(pool, table, lengths, heads, rows)
    pool.release(slot, live)


def drop_lists(pool: PagePool, table, lengths, heads, rows):
    """Rows that hold no slot (stores): their list pages back, the rows empty."""
    tab, _, _, _, held = listed(pool, table, lengths, heads, rows)
    pool.pages.give(tab, held)
    for t, value in ((table, pool.sink), (lengths, 0), (heads, 0)):
        t.index_fill_(0, rows.long(), value)


def state_columns(pool: PagePool, lengths, store_rows, gate_only: bool) -> torch.Tensor:
    """[n] the state columns of group lanes whose stores are store_rows (-1: none)."""
    stored = torch.where(store_rows >= 0, lengths[store_rows.clamp(min=0).long()].long(), 0)
    return torch.zeros_like(stored) if gate_only else (stored + pool.page_size - 1) // pool.page_size


def _store(pool: PagePool, table, lengths, heads, store_rows):
    """The stores' entries in store order: slots, R, positions and the live mask [n, S]."""
    _, slot, r, live, _ = listed(pool, table, lengths, heads, store_rows.clamp(min=0).long())
    live &= (store_rows >= 0)[:, None]
    return slot.long(), r, pool.pos[slot.long()], live


def held_store(pool: PagePool, table, lengths, heads, rows, store_rows, *, gate_only: bool):
    """The store entries group lanes hold, in store order: (slot, the lane's R, position,
    held) [n, S] (RefMem: through the lane's keep bits; one-shot: the store's kept
    entries, with the store's R); store row -1: none."""
    size = pool.page_size
    sslot, sr, spos, slive = _store(pool, table, lengths, heads, store_rows)
    if gate_only:
        return sslot, sr, spos, slive & (sr >= LOG_HALF)
    tab = table[rows].long()
    e = torch.arange(sslot.size(1), device=sslot.device).expand_as(sslot)
    page = torch.where(slive, tab.gather(1, (e // size).clamp(max=tab.size(1) - 1)), pool.sink)
    held = slive & ((pool.lists[page, (e % size) // BITS] >> (e % size % BITS)) & 1).bool()
    return sslot, pool.r[page, e % size], spos, held


def lane_columns(pool: PagePool, table, lengths, heads, rows, store_rows, *, gate_only: bool) -> torch.Tensor:
    """[n, cols] the columns whose pages rows hold: a group lane's state columns and its
    queue's (store row -1: a plain row's queue)."""
    first = state_columns(pool, lengths, store_rows, gate_only)
    cols = table.size(1)
    held = held_columns(heads[rows].long(), lengths[rows].long(), pool.page_size, cols, first)
    return held | (torch.arange(cols, device=table.device)[None, :] < first[:, None])


def lane_entries(pool: PagePool, table, lengths, heads, rows, store_rows, *, gate_only: bool):
    """Group lanes' whole memories: (slot, R, position, live) [n, m], the store entries
    each holds (held_store) then its queue's, and its held columns (state and queue) [n, cols]."""
    first = state_columns(pool, lengths, store_rows, gate_only)
    tab, slot, r, live, _ = listed(pool, table, lengths, heads, rows, first)
    sslot, lane_r, spos, shold = held_store(pool, table, lengths, heads, rows, store_rows, gate_only=gate_only)
    return (torch.cat([sslot, slot.long()], 1), torch.cat([lane_r, r], 1), torch.cat([spos, pool.pos[slot.long()]], 1),
            torch.cat([shold, live], 1)), tab, lane_columns(pool, table, lengths, heads, rows, store_rows,
                                                            gate_only=gate_only)


def store_starts(pool: PagePool, table, lengths, heads, rows, cut, window: int) -> torch.Tensor:
    """[n, window + 2] for stores (rows, holding their slots, in bucket order for cut
    [n], their prompt length): the first entry of each bucket k (positions congruent
    to cut + k mod window), the end, and cut."""
    _, slot, _, live, _ = listed(pool, table, lengths, heads, rows)
    key = torch.where(live, torch.remainder(pool.pos[slot.long()].long() - cut.long()[:, None], window), window)
    want = torch.arange(window + 1, device=table.device).expand(rows.numel(), window + 1).contiguous()
    starts = torch.searchsorted(key.contiguous(), want)
    return torch.cat([starts, cut.long()[:, None]], 1).to(torch.int32)


def convert(pool: PagePool, table, lengths, heads, rows, store_rows, cut, next_pos, *, window: int, gate_only: bool):
    """Plain forks of their stores (rows; store_rows [n]; cut [n] the stores' prompt
    length; next_pos [n] the lanes' next positions) become group lanes: the store
    entries each holds leave its queue (RefMem: into its keep bits and R; one-shot:
    the store's kept entries), its other entries stay in its queue."""
    size, device = pool.page_size, table.device
    n = rows.numel()
    tab, slot, r, live, held = listed(pool, table, lengths, heads, rows)
    slot = slot.long()
    pos = pool.pos[slot].long()
    prompt = live & (pos < cut[:, None])
    stored = prompt if not gate_only else prompt & (r >= LOG_HALF)
    pool.pages.give(tab, held)
    table[rows] = torch.full_like(tab, pool.sink).to(table.dtype)
    first = torch.zeros(n, dtype=torch.long, device=device)
    if not gate_only:
        # each prompt entry's store entry, by its slot (the lane holds it, so the slot is the store's)
        sslot, _, _, slive = _store(pool, table, lengths, heads, store_rows)
        first = (slive.sum(1) + size - 1) // size
        col = torch.arange(table.size(1), device=device)[None, :]
        need = col < first[:, None]
        state = torch.where(need, pool.pages.take(need).long(), pool.sink)
        key, order = torch.where(slive, sslot, pool.num_slots + 1).sort(dim=1)
        at = torch.searchsorted(key, torch.where(stored, slot, 0)).clamp(max=key.size(1) - 1)
        e = torch.where(stored, order.gather(1, at), 0)
        assert bool((key.gather(1, at) == slot)[stored].all()), "a lane's prompt entry is not in its store"
        page = torch.where(stored, state.gather(1, (e // size).clamp(max=table.size(1) - 1)), pool.sink)
        pool.lists[state.flatten()[need.flatten()]] = 0
        pool.r[page, e % size] = r
        word = page * size + (e % size) // BITS
        bits = torch.where(stored, torch.ones_like(e) << (e % size % BITS), 0).to(pool.lists.dtype)
        # a lane not stored adds zero: on a word of its own lane number (PagePool.spread)
        lane = torch.arange(word.numel(), device=word.device).view(word.shape)
        word = torch.where(stored, word, lane % pool.lists.numel())
        pool.lists.view(-1).index_put_((word,), bits, accumulate=True)
        table[rows] = state.to(table.dtype)
    lay_out(pool, table, rows, lengths, heads, slot, r, pos, live & ~stored, next_pos, window=window, first=first)


def materialize(pool: PagePool, table, lengths, heads, rows, store_rows, next_pos, *, window: int, gate_only: bool):
    """Group lanes become plain queues of their whole memories (lane_entries), holds unchanged."""
    (slot, r, pos, live), tab, held = lane_entries(pool, table, lengths, heads, rows, store_rows, gate_only=gate_only)
    pool.pages.give(tab, held)
    table[rows] = torch.full_like(tab, pool.sink).to(table.dtype)
    lay_out(pool, table, rows, lengths, heads, slot, r, pos, live, next_pos, window=window)


def free_lanes(pool: PagePool, table, lengths, heads, rows, store_rows, *, gate_only: bool):
    """Empty group lanes: each slot they hold one holder less (free at none), their pages back."""
    (slot, _, _, live), tab, held = lane_entries(pool, table, lengths, heads, rows, store_rows, gate_only=gate_only)
    pool.release(slot, live)
    pool.pages.give(tab, held)
    for t, value in ((table, pool.sink), (lengths, 0), (heads, 0)):
        t.index_fill_(0, rows.long(), value)


def attend_group(q, pool: PagePool, table, lengths, heads, rows, store_rows, scale: float, *, gate_only: bool):
    """The attention in fp32 torch (the reference): q [n, gqa, head_dim] of each row
    over its whole memory (a group lane's: lane_entries; a row in no group, store row
    -1: its queue), one softmax; a row with none reads zeros. -> [n, gqa, head_dim]."""
    (slot, _, _, live), _, _ = lane_entries(pool, table, lengths, heads, rows, store_rows, gate_only=gate_only)
    keys, values = pool.k[slot, 0, 0].float(), pool.v[slot, 0, 0].float()
    scores = torch.einsum("ngd,nkd->ngk", q.float(), keys) * scale
    scores = scores.masked_fill(~live[:, None, :], float("-inf"))
    out = torch.einsum("ngk,nkd->ngd", torch.nan_to_num(scores.softmax(-1)), values)
    return out.to(q.dtype)


def group_plan(lane_group: torch.Tensor, flat: torch.Tensor):
    """A decode batch's groups by device ops (recordable): lane_group [B] (-1: no
    group), flat a buffer of at least B * B + 1 entries. Returns leader [B] (a
    group's first lane), count [B] (its lanes in the batch) and members [B, B]
    (a view of flat): a leader's row lists its group's lanes in order, the other
    entries unspecified."""
    b = lane_group.numel()
    lane = torch.arange(b, device=lane_group.device)
    grouped = lane_group >= 0
    same = (lane_group[:, None] == lane_group[None, :]) & grouped[:, None]
    first = torch.where(same, lane[None, :], b).amin(dim=1)
    rank = (same & (lane[None, :] < lane[:, None])).sum(dim=1)
    # each grouped lane writes its entry of its leader's row; the others write past the rows
    flat.index_put_((torch.where(grouped, first * b + rank, b * b),), lane.to(flat.dtype))
    return grouped & (first == lane), same.sum(dim=1).to(torch.int32), flat[: b * b].view(b, b)


def merge(acc: torch.Tensor, top: torch.Tensor, mass: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Partial attentions merged by log-sum-exp, in fp32: acc [n, P, gqa, head_dim]
    the unnormalised outputs (sum of exp(score - top) v), top and mass [n, P, gqa]
    each part's max score and softmax mass (mass 0: an empty part, whatever its
    other values). A row with no keys reads zeros. -> [n, gqa, head_dim]."""
    seen = mass > 0
    peak = torch.where(seen, top, float("-inf")).amax(dim=1, keepdim=True)
    weight = torch.where(seen, torch.exp(top - peak), 0.0)
    num = (torch.where(seen[..., None], acc, 0.0) * weight[..., None]).sum(dim=1)
    den = (mass * weight).sum(dim=1)
    return (num / torch.where(den > 0, den, 1.0)[..., None]).to(dtype)


# ---------------------------------------------------------------- dense (no eviction)
#
# Nothing is evicted, so a request's memory is its token row (SGLang's req_to_token:
# one token index per position, each token's K/V for every layer at that index):
# its first `shared` positions are a prefix the prefix cache shares, the rest its
# own. Requests whose prefixes end on the same token index share the whole prefix;
# a group's leader reads it once, each row reads its own positions past it.


def dense_keys(req_to_token: torch.Tensor, slots: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """Each lane's group key by device ops: the token index its shared prefix ends on (-1: none)."""
    m = shared[slots].long()
    last = req_to_token[slots, (m - 1).clamp(min=0)]
    return torch.where(m > 0, last, -1).to(torch.int32)


def attend_dense(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, scale: float):
    """The reference: q [B * kv_heads, gqa, head_dim] (row = lane * kv_heads + head)
    over each lane's positions 0 .. seq_len - 1 in fp32; k_buffer [tokens, kv_heads,
    head_dim] one layer's. -> [B * kv_heads, gqa, head_dim] in q's dtype."""
    b, kv = slots.numel(), k_buffer.size(1)
    width = int(req_to_token.size(1))
    col = torch.arange(width, device=q.device)
    tokens = req_to_token[slots.long()].long()  # [B, width]
    valid = col[None, :] < seq_lens.long()[:, None]
    keys = k_buffer[tokens].float().permute(0, 2, 1, 3).reshape(b * kv, width, -1)
    values = v_buffer[tokens].float().permute(0, 2, 1, 3).reshape(b * kv, width, -1)
    scores = torch.einsum("ngd,nkd->ngk", q.float(), keys) * scale
    scores = scores.masked_fill(~valid.repeat_interleave(kv, 0)[:, None, :], float("-inf"))
    return torch.einsum("ngk,nkd->ngd", torch.nan_to_num(scores.softmax(-1)), values).to(q.dtype)
