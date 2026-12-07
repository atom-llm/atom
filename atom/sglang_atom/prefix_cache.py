# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 'atom' prefix cache: SGLang's prefix matching on the memory's prompt
checkpoints (sglang_atom.core).

SGLang samples n > 1 completions of a prompt as a warm-up request (the prompt,
no new token) and then n requests of the same prompt matched against its prefix
cache. A warm-up's match records that its prompt end makes a checkpoint with a
budget of n forks (no checkpoint is made when one for the same prompt can still
be forked: that one's budget grows by n instead); the memory makes it during
the warm-up's prefill, and it is registered here, keyed by the prompt's tokens,
when the warm-up finishes. A request whose prompt starts with a registered
checkpoint's tokens matches it (the prefix SGLang then skips is the
checkpoint's length, the prompt less its last token), is locked to it from
admission to release, and claims its fork at allocation (the allocator charges
the fork's list entries); the memory forks it when its extend begins.

SGLang's own tree stays off (the cache is built disabled), and its token ids
are virtual. The memory a checkpoint holds is in no request's charge: at idle
it is the cache's evictable size, and SGLang's evictions release unlocked
checkpoints.
"""

import torch
from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams, MatchResult, TreeLock
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

from sglang_atom.core import Checkpoint, prompt_key

NAME = "atom"


def warm_up_samples(req) -> int:
    """n when the request is SGLang's warm-up of n > 1 samples (no new token), else 0."""
    params = req.sampling_params
    n = getattr(params, "n", 1) or 1
    return n if n > 1 and params.max_new_tokens == 0 else 0


class AtomPrefixCache(UnifiedRadixCache):
    def __init__(self, params):
        self.wanted = set()  # rids whose warm-up already asked for (or grew) a checkpoint
        params.disable = True  # SGLang's tree off: matching, locks and eviction are the checkpoints'
        super().__init__(params)

    @property
    def memory(self):
        return self.token_to_kv_pool_allocator.aux.memory

    def supports_prefix_sharing(self) -> bool:
        return True

    def match_prefix(self, params):
        memory, key, req = self.memory, params.key, params.req
        ck = memory.match(key.token_ids, len(key), key.cache_salt)
        if req is not None and req.rid not in self.wanted and (n := warm_up_samples(req)):
            self.wanted.add(req.rid)
            prompt = len(req.origin_input_ids)
            if ck is not None and ck.length == prompt - 1:
                ck.budget += n
            else:
                memory.want[req.rid] = (prompt, min(n, memory.share_fanout))
        if ck is None:
            return self._match_tree(params)
        return MatchResult(device_prefix_len=ck.length, last_device_node=ck, last_host_node=ck, best_match_node=ck)

    def lock(self, node, *args, **kwargs):
        if isinstance(node, Checkpoint):
            node.locks += 1
            return TreeLock(node, DecLockRefParams())
        return super().lock(node, *args, **kwargs)

    def unlock(self, lock):
        if lock is not None and isinstance(lock.node, Checkpoint):
            lock.node.locks -= 1
            return
        super().unlock(lock)

    def prefix_device_indices(self, req) -> torch.Tensor:
        """The matched prefix's (virtual) token ids; the request's fork is claimed once its slot is known."""
        assert isinstance(req.last_node, Checkpoint) and req.prefix_len == req.last_node.length, (req.rid, req.prefix_len)
        self.memory.pending.append((req, req.last_node))
        return torch.zeros(req.prefix_len, dtype=torch.int64, device=self.device)

    def checkpoint(self, req, *, up_to: int, **kwargs):
        super().checkpoint(req, up_to=up_to, **kwargs)
        ck = self.memory.made.pop(req.rid, None)
        if ck is not None:
            self.memory.register(ck, prompt_key(req.origin_input_ids, ck.length, req.cache_salt))

    def on_release(self, req, *, checkpointed: bool):
        super().on_release(req, checkpointed=checkpointed)
        self.memory.forget(req.rid)
        self.wanted.discard(req.rid)

    def evictable_size(self):
        """At idle, the memory the checkpoints hold (all SGLang's capacity misses then);
        while requests run, none (admission never counts on evicting a checkpoint)."""
        allocator = self.token_to_kv_pool_allocator
        if self.memory.live or not self.memory.checkpoints:
            return 0
        return max(allocator.size - allocator.available_size(), 0)

    def evict(self, params):
        from sglang.srt.mem_cache.base_prefix_cache import EvictResult

        before = self.token_to_kv_pool_allocator.available_size()
        self.token_to_kv_pool_allocator.evict_to_free_tokens(self, before + params.num_tokens)
        return EvictResult(num_tokens_evicted=max(self.token_to_kv_pool_allocator.available_size() - before, 0))

    def evict_for_alloc(self, params, *, allocation_reclaim_satisfied=None):
        return self.evict(params)

    def reset(self):
        super().reset()
        self.wanted.clear()


def factory(ctx):
    from sglang.srt.mem_cache.registry import create_unified_radix_cache

    return create_unified_radix_cache(ctx, cache_class=AtomPrefixCache)
