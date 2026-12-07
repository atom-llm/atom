# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One pool shared by every layer: token slots and the rows' list pages.

A token slot holds one token of one (layer, KV head): K, V, the original
position (pos), with the key gate the key-side keep logit (bias), and its
holder count (holders: the list entries naming it). K and V are laid out as
pages of one token ([slots, 1, 1, head_dim]), so a row's slot ids are an
attention page table.

A list page holds `page_size` entries of one (layer, KV head) row, each a slot
id (lists) and that row's log-retention R for the token (r). A row lists its
pages in its block-table row, its entries a queue from its head (atom.engine.decode);
it holds exactly the pages its entries cover, and its other columns point at the
sink page, which is never handed out, so the writes of masked lanes land there
(the sink slot likewise). Rows forked from one memory list the same slots, each
with its own R; a slot returns to the pool when its last holder drops it.

Free slots and free pages sit on stacks in device memory and are taken and
returned by tensor ops inside a step, with no host synchronization. The host
reads the free counts late, for admission; `short` records a take a stack
could not serve, after which the pool's state is invalid.
"""

import torch


class FreeStack:
    """Free ids 0 .. n - 1 in stack[:top]; id n is the sink, which takes the
    writes of masked lanes."""

    def __init__(self, n: int, device, short: torch.Tensor):
        self.n, self.sink, self.short = n, n, short
        self.stack = torch.arange(n + 1, dtype=torch.int32, device=device)
        self.top = torch.full((), n, dtype=torch.int64, device=device)
        self.low = self.top.clone()  # the fewest free ids since the last mark

    def take(self, need: torch.Tensor) -> torch.Tensor:
        """A free id for each set lane of `need` (bool, any shape), the sink elsewhere,
        including the set lanes the stack cannot serve (`short` records them)."""
        flat = need.reshape(-1)
        at = self.top - torch.cumsum(flat, 0)
        served = at >= 0
        self.short |= (flat & ~served).any()
        ids = torch.where(flat & served, self.stack[at.clamp(min=0)], self.sink)
        self.top -= flat.sum()
        self.observe()
        return ids.reshape(need.shape)

    def observe(self):
        """The low-water mark follows the top (device ops alone: recordable in a CUDA graph)."""
        self.low.copy_(torch.minimum(self.low, self.top))

    def mark(self):
        """The low-water mark restarts at the top."""
        self.low.copy_(self.top)

    def give(self, ids: torch.Tensor, mask: torch.Tensor):
        """Return the ids of the set lanes of `mask` (distinct) to the stack."""
        flat = mask.reshape(-1)
        at = torch.where(flat, self.top + torch.cumsum(flat, 0) - 1, self.n)
        self.stack[at] = ids.reshape(-1).to(torch.int32)
        self.top += flat.sum()

    def reset(self):
        self.stack.copy_(torch.arange(self.n + 1, dtype=torch.int32, device=self.stack.device))
        self.top.fill_(self.n)

    def free(self) -> int:
        """The free count (a host synchronization)."""
        return int(self.top)


class PagePool:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        key_bias: bool,
        num_slots: int | None = None,  # default: a slot per list entry
    ):
        num_slots = num_pages * page_size if num_slots is None else num_slots
        self.num_pages, self.page_size, self.sink, self.num_slots = num_pages, page_size, num_pages, num_slots
        self.short = torch.zeros((), dtype=torch.bool, device=device)
        # token slots, the sink last
        self.k = torch.zeros((num_slots + 1, 1, 1, head_dim), dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.pos = torch.zeros(num_slots + 1, dtype=torch.int32, device=device)
        self.bias = torch.zeros(num_slots + 1, dtype=torch.float32, device=device) if key_bias else None
        self.holders = torch.zeros(num_slots + 1, dtype=torch.int32, device=device)
        self.slots = FreeStack(num_slots, device, self.short)
        # list pages, the sink last
        self.lists = torch.full((num_pages + 1, page_size), num_slots, dtype=torch.int32, device=device)
        self.r = torch.zeros((num_pages + 1, page_size), dtype=torch.float32, device=device)
        self.pages = FreeStack(num_pages, device, self.short)

    def new_table(self, rows: int, cols: int) -> torch.Tensor:
        """A block table of empty rows."""
        return torch.full((rows, cols), self.sink, dtype=torch.int32, device=self.k.device)

    def hold(self, slots: torch.Tensor, mask: torch.Tensor):
        """One more holder for the slot of each set lane (slots may repeat)."""
        flat = mask.reshape(-1)
        self.holders.scatter_add_(0, self.spread(slots.reshape(-1).long(), flat), flat.to(torch.int32))

    def spread(self, ids: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
        """An accumulate's slot indices, each masked lane (which adds zero) on the slot of its
        own lane number rather than on the sink: CUDA's accumulates walk an index's duplicates
        serially (index_put_ in one program after a sort, atomics on one address), so one
        index taking every masked lane serializes the call."""
        lane = torch.arange(flat.numel(), device=flat.device)
        return torch.where(flat, ids, lane % (self.num_slots + 1))

    def release(self, slots: torch.Tensor, mask: torch.Tensor):
        """One holder less for the slot of each set lane (slots may repeat across
        lanes); a slot left with none returns to the free stack, once."""
        flat = mask.reshape(-1)
        ids = torch.where(flat, slots.reshape(-1).long(), self.slots.sink)
        # index_put_ alone writes the pool's tensors: compiled, a scatter op copies the whole tensor
        self.holders.index_put_((self.spread(ids, flat),), -flat.to(torch.int32), accumulate=True)
        dead = flat & (self.holders[ids] == 0)
        # one pushing lane per freed slot: the highest lane that dropped it, the
        # last of its run of equal ids in a stable sort
        key, order = torch.sort(torch.where(dead, ids, self.slots.sink), stable=True)
        last = torch.cat([key[1:] != key[:-1], torch.ones_like(key[:1], dtype=torch.bool)])
        first = dead & torch.zeros_like(dead).index_put_((order,), last)
        self.slots.give(ids, first)

    def clear(self):
        """Every slot and page free."""
        self.slots.reset()
        self.pages.reset()
        self.holders.zero_()
        self.short.fill_(False)

    def free_pages(self) -> int:
        """The free list-page count (a host synchronization)."""
        return self.pages.free()

    def free_slots(self) -> int:
        """The free slot count (a host synchronization)."""
        return self.slots.free()

    def in_use_peak(self) -> tuple[int, int]:
        """The most token slots and list pages in use at once since the last mark, as
        the stacks' low-water marks saw them (a take updates its stack's; code that
        takes inside a kernel calls observe after it). A host synchronization."""
        self.slots.observe()
        self.pages.observe()
        return self.num_slots - int(self.slots.low), self.num_pages - int(self.pages.low)

    def mark(self):
        self.slots.mark()
        self.pages.mark()

    def bytes_per(self) -> tuple[int, int]:
        """Bytes per token slot (K, V, position, holder count, the key logit when kept)
        and per list page (a slot id and R per entry)."""
        slot = 2 * self.k.size(-1) * self.k.element_size() + 8 + (4 if self.bias is not None else 0)
        return slot, self.page_size * 8
