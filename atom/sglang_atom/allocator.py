# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang's token allocator and prefill budget under the 'atom' backend.

The memory stores nothing under SGLang's token ids, so they are virtual (zeros,
SGLang's padding slot) and cost nothing; SGLang keeps counting dense tokens,
and every capacity it reads is the memory's in dense tokens (sglang_atom.core:
U slots and U list entries each), from the host ledger, read from the pool at
each decision that finds it inexact (one host synchronization, the GPU idle
without overlap scheduling). Each forward's worst case is charged when SGLang
allocates it (the backend's aux cache), so no take runs a stack short.
Retraction stays SGLang's: a decode step needs U slots and U entries per
request, and the check SGLang's retract loop repeats reads the pool afresh after
each release. With prompt sharing (sglang_atom.prefix_cache), SGLang's evictions
release unlocked prompt checkpoints, oldest first.

Admission by chunk (the served config's `dms_chunk_admission`, off by default):
SGLang admits a prompt when its whole length, uncompressed, fits the free memory.
With it on, a prompt longer than one prefill chunk that this rule refuses enters
when its first chunk fits beyond the answers still owed to the requests that hold
memory (each one's new tokens left, in the worst case), and until its prefill ends
every chunk and every admission keeps that reserve. So the requests that decode
never wait for the prompt, the prompt waits only for them to finish, and a prompt
that cannot go on with no other request holding memory fails. SGLang prefills one
prompt in chunks at a time. The allocator's `by_chunk` is None with the rule off,
else whether the prompt in chunks entered by it; `holders` are the requests that
ran a forward (the plugin's scheduler hook keeps both).
"""

import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.prefill_budget import PrefillBudget


class AtomTokenAllocator(BaseTokenToKVPoolAllocator):
    def __init__(self, size: int, dtype: torch.dtype, device, kvcache):
        super().__init__(size, 1, dtype, device, kvcache, need_sort=False)
        self.aux = None  # the backend's aux cache, bound once the memory is built
        self.by_chunk, self.holders = None, []  # admission by chunk: off

    def bind(self, aux):
        self.aux, self.size = aux, aux.dense_capacity

    @property
    def memory(self):
        return self.aux.memory

    def clear(self):
        pass  # a flush clears the memory through ReqToTokenPool.clear

    def answers(self) -> int:
        """The new tokens left to the requests that hold memory."""
        return sum(max(r.sampling_params.max_new_tokens - len(r.output_ids), 0)
                   for r in self.holders if not r.finished() and r.kv.req_pool_idx is not None)

    def max_new_tokens_for_memory(self, input_tokens, max_new_tokens, **kwargs):
        if self.by_chunk is None:
            return super().max_new_tokens_for_memory(input_tokens, max_new_tokens, **kwargs)
        return max_new_tokens  # a prompt's memory is not its length: admission decides

    def alloc(self, need_size: int):
        return torch.zeros(need_size, dtype=torch.int64, device=self.device)

    def free(self, free_index: torch.Tensor):
        pass

    def available_size(self):
        if self.aux is None:
            return self.size
        if not self.memory.live and not self.memory.ledger.exact:
            self.memory.refresh()  # idle: SGLang's leak check needs the exact count
        return self.memory.available()

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        assert num_mixed_decode_tokens == 0, "mixed chunks are not served"
        if not self.memory.ledger.exact:
            self.memory.refresh()
        return AtomPrefillBudget(self, tree_cache)

    def check_decode_capacity(self, *, num_tokens, tree_cache, requests=None, spec_algorithm=None) -> bool:
        fits = self.memory.fits(num_tokens)
        if not fits and self.memory.checkpoints:
            self.evict_to_free_tokens(tree_cache, num_tokens)
            fits = self.memory.fits(num_tokens)
        if not fits and self.aux.census is not None:
            self.aux.census.refused()
        return fits

    def evict_to_free_tokens(self, tree_cache, num_tokens):
        """Release unlocked prompt checkpoints until `num_tokens` dense tokens fit (the pool read after each)."""
        memory = self.memory

        def enough():
            memory.refresh()
            return memory.available() >= num_tokens

        if memory.checkpoints and memory.evict(enough) and self.aux.census is not None:
            self.aux.census.stats["evictions"] = memory.stats["evicted"]

    def verify_byte_accounting(self) -> list:
        """At idle: no memory held, every slot and page free (the census under ATOM_CENSUS)."""
        return self.aux.idle_violations()

    def resize(self, config):
        raise NotImplementedError("the dms memory is sized once")


class AtomPrefillBudget(PrefillBudget):
    """One decode step of headroom per live request, and a chunked continuation
    that does not fit parks (resuming once decodes free memory) instead of being
    forced through. With no request holding memory, the prompt checkpoints'
    memory counts too: SGLang's allocation evicts them for what it admits."""

    def _available_and_evictable(self):
        evictable = self.tree_cache.evictable_size() if self.tree_cache is not None else 0
        allocator = self.allocator
        return allocator.available_size() + evictable - (
            allocator.answers() if allocator.by_chunk else len(allocator.memory.live))

    def check_prefill(self, *, extend_input_len, total_tokens, chunk_limit, **kwargs):
        fits, limit = super().check_prefill(extend_input_len=extend_input_len, total_tokens=total_tokens,
                                            chunk_limit=chunk_limit, **kwargs)
        allocator = self.allocator
        if fits or allocator.by_chunk is None or not chunk_limit or extend_input_len <= chunk_limit:
            return fits, limit
        evictable = self.tree_cache.evictable_size() if self.tree_cache is not None else 0
        room = allocator.available_size() + evictable - allocator.answers() - self.total_offset
        if chunk_limit + total_tokens - extend_input_len >= room:  # the first chunk, the prompt's own answer and overhead
            return False, None
        allocator.by_chunk = True
        return True, chunk_limit

    def available_chunk_tokens(self, chunk_limit: int):
        available = min(chunk_limit, int(self.remaining_current))
        if available <= 0 and self.allocator.aux.census is not None:
            self.allocator.aux.census.stats["parks"] += 1
        if available <= 0 and self.allocator.by_chunk and len(self.allocator.memory.live) <= 1:
            raise RuntimeError("a prompt admitted by chunk cannot go on and no other request holds memory: "
                               "its memory and its answer do not fit")
        return available if available > 0 else None
