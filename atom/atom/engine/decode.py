# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-window memory steps on the shared pool (torch reference).

A row (one request's layer and KV head) is a queue of list entries (a token
slot and the row's R for it) in bucket order: an entry's bucket is its
position's offset from the row's next position modulo the window, and the
queue lists bucket 0 first, then 1, ..., each bucket in position order. Bucket
0 is exactly the entries due at the next step (age a positive multiple of the
window), so a step reads them at the queue's front, enforces them, and appends
their survivors and the new token at its back, the next step's last bucket: its
work is the due entries and the new token, never the whole memory. The order
is a function of the entries alone, so equal memories are laid out alike.

The queue is circular over the row's block-table columns: entry j of the queue
sits at logical index (head + j) mod (columns x page size), on the page of
column (that // page size); a row holds exactly the pages its entries cover,
the other columns name the sink page. A row in a group (atom.engine.share)
keeps its state over the group's store in its first columns and its queue in
the rest (`first` columns before it).

Inside a step each row's list pages are taken and returned, the new token takes
a fresh slot, and a slot its evictions leave without a holder returns to the
pool. `append_rows` writes tokens into fresh slots, `write_rows` lays rows out
from given entries, `fork_rows` gives rows their own queues over another row's
slots, `free_rows` empties rows. All work on the rows `rows` of one layer's
block table, lengths and heads; rows of a batch may sit at different positions.
"""

import torch

from atom.engine.pool import PagePool
from atom.engine.state import LOG_HALF, gate_only_log_retention

BITS = 31  # keep bits per int32 word of a group lane's state page (the sign bit unused)


def lanes_of(max_context_length: int, window: int) -> int:
    """The most entries one step scores in a row: a bucket holds distinct positions
    congruent mod window below the context, plus the new token."""
    return max_context_length // window + 1


def table_cols(max_context_length: int, window: int, page_size: int) -> int:
    """Block-table columns a row needs: its longest memory, a step's survivors and new
    token appended before its front pages return, a partial page at each end, and a
    group lane's state pages beside its own tokens' queue."""
    return -(-(max_context_length + lanes_of(max_context_length, window)) // page_size) + 2


def _gather(t: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return t.gather(1, index)


def locate(tab: torch.Tensor, head: torch.Tensor, entry: torch.Tensor, size: int, first=None):
    """List page and offset of queue entries `entry` [n, m] (offsets from the head) of
    rows whose tables are tab [n, cols] (long), heads head [n] (long), queues from
    column first [n] (None: 0)."""
    cols = tab.size(1)
    first = torch.zeros_like(head) if first is None else first
    at = (head[:, None] + entry) % ((cols - first) * size)[:, None]
    return _gather(tab, first[:, None] + at // size), at % size


def held_columns(head, length, size: int, cols: int, first=None):
    """[n, cols]: the columns whose pages a queue's entries cover (circularly)."""
    first = torch.zeros_like(head) if first is None else first
    span = cols - first
    pages = torch.where(length > 0, (head % size + length + size - 1) // size, 0)
    col = torch.arange(cols, device=head.device)[None, :]
    return (col >= first[:, None]) & (torch.remainder(col - first[:, None] - head[:, None] // size, span[:, None])
                                      < pages[:, None])


def listed(pool: PagePool, table, lengths, heads, rows, first=None):
    """The rows' queues up to the longest (a host synchronization): their tables [n,
    cols] (long), the slots [n, width] and R in queue order, the live entries, and the
    held columns."""
    size = pool.page_size
    lens, head = lengths[rows].long(), heads[rows].long()
    width = max(int(lens.max()) if lens.numel() else 0, 1)
    tab = table[rows].long()
    entry = torch.arange(width, device=table.device).expand(rows.numel(), width)
    page, off = locate(tab, head, entry, size, first)
    live = entry < lens[:, None]
    page = torch.where(live, page, pool.sink)
    return tab, pool.lists[page, off], pool.r[page, off], live, held_columns(head, lens, size, table.size(1), first)


def _write_slots(pool: PagePool, slot: torch.Tensor, k, v, pos, key_bias, held: torch.Tensor):
    """Fill the slots `slot` (int32, any shape; masked lanes on the sink) with
    their tokens; `held` gives each its first holder."""
    idx = slot.long()
    pool.k[idx] = k.reshape(*slot.shape, 1, 1, k.size(-1))
    pool.v[idx] = v.reshape(*slot.shape, 1, 1, v.size(-1))
    pool.pos[idx] = pos.to(torch.int32)
    if pool.bias is not None:
        pool.bias[idx] = key_bias.float()
    pool.holders[idx] = held.to(torch.int32)


def write_rows(pool: PagePool, table, lengths, heads, rows, slot, r, pos, valid, next_pos, *, window: int):
    """Rows `rows` hold the entries (slot, r) [n, m] where `valid`, each with its token's
    position pos [n, m], in bucket order for the next position next_pos [n], from
    column 0, head 0, on their own pages first (fresh ones taken past them, the rest
    returned). Slot holds are unchanged."""
    size, cols = pool.page_size, table.size(1)
    tab, head, lens = table[rows].long(), heads[rows].long(), lengths[rows].long()
    held = torch.where(lens > 0, (head % size + lens + size - 1) // size, 0)[:, None]
    j = torch.arange(cols, device=table.device)[None, :]
    own = _gather(tab, torch.remainder(head[:, None] // size + j, cols))  # the row's pages in queue order
    need = ((valid.sum(1) + size - 1) // size)[:, None]
    pool.pages.give(own, (j < held) & (j >= need))
    table[rows] = torch.where((j < held) & (j < need), own, pool.sink).to(table.dtype)
    lay_out(pool, table, rows, lengths, heads, slot, r, pos, valid, next_pos, window=window)


def lay_out(pool: PagePool, table, rows, lengths, heads, slot, r, pos, valid, next_pos, *, window: int, first=None):
    """write_rows on rows whose queue columns from first [n] (None: 0; the columns
    before it are left as they are) hold pages to reuse or the sink, fresh pages taken
    where the queue needs more."""
    size, cols = pool.page_size, table.size(1)
    first = torch.zeros(rows.numel(), dtype=torch.long, device=table.device) if first is None else first.long()
    bucket = torch.remainder(pos.long() - next_pos.long()[:, None], window)
    order = torch.where(valid, bucket * (1 << 32) + pos.long(), 1 << 62).argsort(dim=1)
    count = valid.sum(1)
    col = torch.arange(cols, device=table.device)[None, :]
    need = (col >= first[:, None]) & (col < (first + (count + size - 1) // size)[:, None])
    need &= table[rows] == pool.sink
    tab = torch.where(need, pool.pages.take(need).long(), table[rows].long())
    table[rows] = tab.to(table.dtype)
    entry = torch.arange(slot.size(1), device=table.device)[None, :]
    keep = entry < count[:, None]
    page = torch.where(keep, _gather(tab, (first[:, None] + entry // size).clamp(max=cols - 1)), pool.sink)
    pool.lists[page, entry % size] = _gather(slot.to(pool.lists.dtype), order)
    pool.r[page, entry % size] = _gather(r.float(), order)
    lengths[rows] = count.to(lengths.dtype)
    heads[rows] = torch.zeros_like(count).to(heads.dtype)


def append_rows(
    pool: PagePool,
    table: torch.Tensor,  # [table rows, cols] int32, one layer's
    lengths: torch.Tensor,  # [table rows] int32
    heads: torch.Tensor,  # [table rows] int32
    rows: torch.Tensor,  # [n] the table rows written, distinct
    k: torch.Tensor,  # [n, S, head_dim], row i's first counts[i] tokens valid
    v: torch.Tensor,
    pos: torch.Tensor,  # [n, S] original positions
    log_retention: torch.Tensor,  # [n, S] each token's R, its pending decision included
    key_bias: torch.Tensor | None,  # [n, S] key-side keep logits (the pool's key gate)
    counts: torch.Tensor,  # [n]
    next_pos: torch.Tensor,  # [n] the rows' next positions
    *,
    window: int,
):
    """Add tokens to each row's memory in fresh slots; the row is laid out again in
    bucket order for its next position."""
    n, seq = pos.shape
    valid = torch.arange(seq, device=table.device)[None, :] < counts[:, None]
    slot = pool.slots.take(valid)
    _write_slots(pool, slot, k, v, pos, key_bias, valid)
    _, old_slot, old_r, live, _ = listed(pool, table, lengths, heads, rows)
    old_pos = pool.pos[old_slot.long()]
    write_rows(pool, table, lengths, heads, rows, torch.cat([old_slot, slot], 1), torch.cat([old_r, log_retention.float()], 1),
               torch.cat([old_pos, pos.to(old_pos.dtype)], 1), torch.cat([live, valid], 1), next_pos, window=window)


def fork_rows(pool: PagePool, table, lengths, heads, src: torch.Tensor, dst: torch.Tensor):
    """Row dst[i] becomes a copy of row src[i]: its own list pages with the same
    slot ids and R, every listed slot one holder more. src may repeat; the dst
    rows are empty and distinct."""
    tab, slot, _, live, held = listed(pool, table, lengths, heads, src)
    new = pool.pages.take(held).long()
    copy = torch.where(held, tab, pool.sink)
    pool.lists[new] = pool.lists[copy]
    pool.r[new] = pool.r[copy]
    pool.hold(slot, live)
    table[dst] = torch.where(held, new, pool.sink).to(table.dtype)
    lengths[dst] = lengths[src]
    heads[dst] = heads[src]


def free_rows(pool: PagePool, table, lengths, heads, rows: torch.Tensor):
    """Empty the rows: every listed slot one holder less (free at none), their list pages back."""
    tab, slot, _, live, held = listed(pool, table, lengths, heads, rows)
    pool.release(slot, live)
    pool.pages.give(tab, held)
    table.index_fill_(0, rows.long(), pool.sink)
    lengths.index_fill_(0, rows.long(), 0)
    heads.index_fill_(0, rows.long(), 0)


def page_table(pool: PagePool, table, lengths, heads, rows, out: torch.Tensor, first=None):
    """The rows' slot ids in queue order, an attention page table at page size 1:
    out[i, :length] for row rows[i] (out [n, width]), the sink slot at entry 0 of an
    empty row; later columns are left as they are."""
    n, width = out.shape
    entry = torch.arange(width, device=out.device).expand(n, width)
    page, off = locate(table[rows].long(), heads[rows].long(), entry, pool.page_size, first)
    lens = lengths[rows].long()
    keep = entry < lens[:, None]
    out.copy_(torch.where(keep, pool.lists[torch.where(keep, page, pool.sink), off], out))
    out[:, 0] = torch.where(lens > 0, out[:, 0], pool.slots.sink)


def decode_step(
    pool: PagePool,
    table: torch.Tensor,  # [table rows, cols] int32, one layer's
    lengths: torch.Tensor,  # [table rows] int32
    heads: torch.Tensor,  # [table rows] int32
    rows: torch.Tensor,  # [n] this batch's table rows, distinct among active lanes
    positions: torch.Tensor,  # [n] int32, the new token's sequence position
    new_k: torch.Tensor,  # [n, head_dim]
    new_v: torch.Tensor,
    new_key_bias: torch.Tensor | None,  # [n] the new token's key-side keep logit (gate-only: its whole keep logit)
    feature: torch.Tensor | None,  # [n, head_dim] this step's decision feature (None under gate_only)
    *,
    window: int,
    max_context_length: int,
    score_scale: float,
    initial_alpha_bias: float,
    tau: float,
    gate_only: bool = False,
    active: torch.Tensor | None = None,  # [n] bool; None: every lane
    group: tuple | None = None,  # (store_rows [n], -1 for none; starts; base): group lanes' stores (atom.engine.share)
    compiled: bool = False,
):
    """One decode step: enforce the crossings due at this step, append the
    survivors and the new token at the back of the queue, then score this step's
    boundary against them (gate_only: the new token alone, from new_key_bias); a
    group lane (RefMem) does the same on its store's due bucket (the store's bucket
    starts `starts` [stores, window + 2], row store_row - base) through its keep bits
    and R. Scores land in R at production and are enforced one window later.
    An inactive lane (a padded lane of a fixed-size batch; its rows may repeat)
    leaves the pool, the table and the lengths as they were.

    The index work's shapes depend on the batch alone (each row's due bucket read
    in `lanes_of` entries). `compiled` runs it as one inductor graph, the batch
    dimension symbolic; the float maths (the one-shot retention, the scores) stays
    eager, so both are bitwise the eager step. The graph compiles at its first call,
    which must not be inside a CUDA graph capture, and a recompile or an eager
    fallback raises."""
    k = lanes_of(max_context_length, window)
    new_r = gate_only_log_retention(new_key_bias, tau) if gate_only else None
    store_rows, starts, base = group if group is not None and not gate_only else (None, None, 0)
    args = (pool, table, lengths, heads, rows, positions, new_k, new_v, new_key_bias, new_r,
            None if gate_only else feature, active, store_rows, starts, base)
    out = _compiled_body(args, k, window) if compiled else _body(*args, k=k, window=window, compiled=False)
    if gate_only:
        return
    index, keys, key_bias, dec_valid, feature = out
    scores = (keys * feature[:, None, :]).sum(-1) * score_scale + initial_alpha_bias
    if key_bias is not None:
        scores = scores + key_bias
    delta = torch.where(dec_valid, torch.nn.functional.logsigmoid(scores / tau), 0.0)
    _add_scores(pool, index, delta)


def _add_scores(pool: PagePool, index: torch.Tensor, delta: torch.Tensor):
    """Add each lane's score to its entry's R (`index` into R flattened) with the
    cache's scatter_add_ (on CUDA its float atomics flush subnormal sums to zero, as
    the cache's do); lanes without a decision add zero on the sink page."""
    pool.r.view(-1).scatter_add_(0, index.reshape(-1), delta.reshape(-1))


def _front(pool, tab, head, lens, positions, live, k: int, window: int, size: int, first=None):
    """The due bucket at a queue's front, read in k entries: their pages, offsets,
    slots, and whether each is due (a leading run of entries whose age is a
    multiple of the window)."""
    entry = torch.arange(k, device=tab.device)[None, :].expand(tab.size(0), k)
    page, off = locate(tab, head, entry, size, first)
    on = (entry < lens[:, None]) & live[:, None]
    page = torch.where(on, page, pool.sink)
    slot = pool.lists[page, off].long()
    member = on & (torch.remainder(positions.long()[:, None] - pool.pos[slot].long(), window) == 0)
    count = torch.cumprod(member.to(torch.int32), dim=1).sum(1)
    return page, off, slot, entry < count[:, None], count


def _body(pool, table, lengths, heads, rows, positions, new_k, new_v, new_key_bias, new_r, feature, active, store_rows,
          starts, base, *, k: int, window: int, compiled: bool):
    """decode_step's index work, no float arithmetic: the step up to the append
    (the new token's R `new_r` under gate_only), then the scored entries, packed in
    k + 1 lanes (the due survivors, then the new token's lane): their flat index
    into R, keys and key logits (float32), whether each is decided, and the
    decision feature (float32)."""
    if compiled and not torch.compiler.is_compiling():
        raise RuntimeError("the compiled decode step ran eagerly (dynamo disabled, skipped or failed)")
    size, cols = pool.page_size, table.size(1)
    device = table.device
    n = rows.numel()
    lane = torch.arange(k, device=device)[None, :]
    every = torch.ones(n, dtype=torch.bool, device=device) if active is None else active
    tab = table[rows].long()
    lens, head = lengths[rows].long(), heads[rows].long()
    group = store_rows is not None
    if group:
        has = store_rows >= 0
        srow = store_rows.clamp(min=0).long()
        stored = torch.where(has, lengths[srow].long(), 0)
        first = (stored + size - 1) // size  # the lane's state columns
    else:
        first = torch.zeros_like(head)
    span = cols - first

    # the queue's due bucket: evicted entries drop their holds, survivors move to the back
    page, off, slot, due, count = _front(pool, tab, head, lens, positions, every, k, window, size, first)
    r = pool.r[page, off]
    evict = due & (r < LOG_HALF)
    keep = due & ~evict
    survivors = keep.sum(1)
    released, dropped = [slot], [evict]

    if group:
        # the store's due bucket (its range from the store's bucket starts), through the lane's keep bits and R
        sbase = (srow - base).clamp(min=0)
        key = torch.remainder(positions.long() - starts[sbase, window + 1].long(), window)
        lo, hi = starts[sbase, key].long(), starts[sbase, key + 1].long()
        e = lo[:, None] + lane
        sdue = has[:, None] & every[:, None] & (e < hi[:, None])
        spage, soff = locate(table[srow].long(), heads[srow].long(), e, size)
        sslot = pool.lists[torch.where(sdue, spage, pool.sink), soff].long()
        epage = torch.where(sdue, _gather(tab, (e // size).clamp(max=cols - 1)), pool.sink)
        eoff = e % size
        word = eoff // BITS
        bit = (eoff % BITS).to(torch.int32)
        held = sdue & ((pool.lists[epage, word] >> bit) & 1).bool()
        sr = pool.r[epage, eoff]
        sevict = held & (sr < LOG_HALF)
        skeep = held & ~sevict
        released.append(sslot)
        dropped.append(sevict)
        clear = torch.where(sevict, -(torch.ones_like(bit) << bit), 0)
        # on the pool tensor itself (page, word): compiled, a write through a view copies the whole tensor
        pool.lists.index_put_((torch.where(sevict, epage, pool.sink), torch.where(sevict, word, 0)), clear,
                              accumulate=True)
    pool.release(torch.cat(released, 1), torch.cat(dropped, 1))

    # list pages: the front pages the bucket emptied serve the back first (so a step takes
    # at most its row's growth from the free stack), the rest return, the back's others are taken
    nb = torch.where(every, count, 0)
    append = every.long()
    tail = head + lens + survivors
    d = torch.arange(-(-k // size) + 1, device=device)[None, :]
    lo = (head // size)[:, None] + d
    drop = lo < ((head + nb) // size)[:, None]
    dcol = first[:, None] + torch.remainder(lo, span[:, None])
    dropped = _gather(tab, dcol)
    start = torch.where(lens > 0, (head + lens + size - 1) // size, head // size)
    g = torch.arange(-(-(k + 1) // size) + 1, device=device)[None, :]
    hi = start[:, None] + g
    grow = (hi <= (tail // size)[:, None]) & every[:, None]
    reuse = grow & (g < drop.sum(1, keepdim=True))
    pool.pages.give(dropped, drop & (d >= grow.sum(1, keepdim=True)))
    taken = torch.where(reuse, _gather(dropped, g.clamp(max=d.size(1) - 1).expand_as(grow)),
                        pool.pages.take(grow & ~reuse).long())
    gcol = first[:, None] + torch.remainder(hi, span[:, None])
    gone = torch.zeros((n, cols + 1), dtype=torch.bool, device=device)
    gone.scatter_(1, torch.where(drop, dcol, cols), True)
    tab = torch.cat([torch.where(gone[:, :cols], pool.sink, tab), torch.zeros_like(tab[:, :1])], 1)
    tab = tab.scatter(1, torch.where(grow, gcol, cols), torch.where(grow, taken, 0))[:, :cols]
    table[rows] = tab.to(table.dtype)

    # the survivors and the new token at the back, in that order (the new token takes a fresh slot)
    rank = torch.cumsum(keep.to(torch.int32), 1) - 1
    back = torch.cat([torch.where(keep, lens[:, None] + rank, 0), (lens + survivors)[:, None]], 1)
    bpage, boff = locate(tab, head, back, size, first)
    write = torch.cat([keep, every[:, None]], 1)
    bpage = torch.where(write, bpage, pool.sink)
    new_slot = pool.slots.take(every)
    _write_slots(pool, new_slot, new_k, new_v, positions, new_key_bias, every)
    pool.lists[bpage, boff] = torch.cat([slot, new_slot[:, None].long()], 1).to(pool.lists.dtype)
    pool.r[bpage, boff] = torch.cat([r, torch.zeros_like(r[:, :1]) if new_r is None else new_r.float()[:, None]], 1)
    lengths[rows] = (lens - evict.sum(1) + append).to(lengths.dtype)
    heads[rows] = torch.where(every, (head + nb) % (span * size), head).to(heads.dtype)
    if new_r is not None:
        return None

    # the scored entries packed: the queue's survivors, the store's kept entries, then the new token
    index = torch.cat([bpage * size + boff, epage * size + eoff], 1) if group else bpage * size + boff
    scored_slot = torch.cat([slot, sslot], 1) if group else torch.cat([slot, new_slot[:, None].long()], 1)
    if group:
        scored_slot = torch.cat([scored_slot, new_slot[:, None].long()], 1)
        index = torch.cat([index[:, :k], index[:, k + 1:], index[:, k:k + 1]], 1)
        decided = torch.cat([keep, skeep, every[:, None]], 1)
    else:
        decided = torch.cat([keep, every[:, None]], 1)
    at = torch.where(decided, torch.cumsum(decided.to(torch.int32), 1) - 1, k + 1)  # k + 1: a dump lane
    at[:, -1] = torch.where(every, k, k + 1)  # the new token's lane is the last
    packed_index = torch.full((n, k + 2), pool.sink * size, dtype=torch.long, device=device)
    packed_index.scatter_(1, at, torch.where(decided, index, pool.sink * size))
    packed_slot = torch.full((n, k + 2), pool.slots.sink, dtype=torch.long, device=device)
    packed_slot.scatter_(1, at, torch.where(decided, scored_slot, pool.slots.sink))
    dec_valid = torch.zeros((n, k + 2), dtype=torch.bool, device=device)
    dec_valid.scatter_(1, at, decided)
    index, dec_slot, dec_valid = packed_index[:, :k + 1], packed_slot[:, :k + 1], dec_valid[:, :k + 1]
    key_bias = None if pool.bias is None else pool.bias[dec_slot]
    return index, pool.k[dec_slot, 0, 0].float(), key_bias, dec_valid, feature.float()


_compiled = torch.compile(_body, fullgraph=True)


def _capturing(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


def _compiled_body(args, k: int, window: int):
    """_body compiled: one graph for every batch size (the lanes' dimension
    symbolic); fullgraph, so a graph break or the recompile limit raises rather
    than running eagerly, and inside a CUDA graph capture a compile raises."""
    if args[4].numel() > 1:
        for t in args[4:13]:
            if t is not None:
                torch._dynamo.mark_dynamic(t, 0)
    if _capturing(args[1]):
        with torch.compiler.set_stance("fail_on_recompile"):
            return _compiled(*args, k=k, window=window, compiled=True)
    return _compiled(*args, k=k, window=window, compiled=True)


def compiled_graphs() -> int:
    """The graphs compiled so far for the compiled step (one per pool and table shape)."""
    return len(torch._C._dynamo.eval_frame._debug_get_cache_entry_list(_body.__code__))
