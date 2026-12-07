# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 'atom_dense' attention backend: a model without compression (every token
kept) on SGLang's own memory, its token pool and its radix cache, which stores a
prompt once for every request that matches it. Each call is the stock FA3
backend's, except decode under dms_read_once (model config): then the requests
whose shared prefixes end on the same token read that prefix once per step, the
group's first lane for all of them, and each request reads its own positions
past it (atom.engine.share.attend_dense; atom.engine.triton_share on CUDA), merged
by log-sum-exp. A request's shared prefix is the prefix its first extend starts
from (the prefix cache's match). Nothing per token is added to SGLang's memory.

The 'atom_private' prefix cache copies a matched prefix's K/V into tokens of the
request's own instead, and the tree's K/V wherever SGLang's cache would move the
request onto the tree's tokens (the reference sharing is checked against).

With ATOM_CENSUS set, the tokens in use at their peak, the requests started from
a shared prefix and the slots freed are written as JSON to that path.

Under dms_fused (dense_server_args(fused=True)) read-once decode is one launch
for both passes and one for the merge (atom.engine.fused.attend_dense_once).
"""

import json
import os

import torch
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

from atom.engine import fused as fused_engine
from atom.engine.share import attend_dense, dense_keys, group_plan, parts


def _attend_dense_torch(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, shared, plan, buffers, scale):
    return attend_dense(q, k_buffer, v_buffer, req_to_token, slots, seq_lens, scale)


class DenseShare:
    """The backend's state beside the stock one: each request slot's shared prefix
    length (ReqToTokenPool's aux cache: reset when SGLang frees the slot), and the
    read-once decode."""

    def __init__(self, runner, read_once: bool, fused: bool = False):
        pool, config = runner.req_to_token_pool, runner.model_config
        self.pool, self.allocator, self.read_once = pool, runner.token_to_kv_pool_allocator, read_once
        self.tokens = runner.token_to_kv_pool  # K and V per layer, [tokens, KV heads, head_dim]
        device = runner.device
        self.shared = torch.zeros(pool.size + 1, dtype=torch.int32, device=device)
        self.started = set()  # request slots past their first extend
        lanes, kv = pool.size + 1, config.get_num_kv_heads(1)
        self.members = torch.zeros(lanes * lanes + 1, dtype=torch.int32, device=device)
        self.plan = None
        if read_once and fused:
            self.parts = fused_engine.Buffers(lanes * kv, 1, config.num_attention_heads // kv, config.head_dim, device)
            self.attend = fused_engine.attend_dense_once
        elif read_once:
            self.parts = parts(lanes * kv, config.num_attention_heads // kv, config.head_dim, device)
            self.attend = _attend_dense_torch
            if str(device).startswith("cuda"):
                from atom.engine.triton_share import attend_dense_triton

                self.attend = attend_dense_triton
        self.path = os.environ.get("ATOM_CENSUS")
        self.stats = dict(peak_used=0, shared_starts=0, frees=0)

    # ReqToTokenPool's aux cache contract
    @property
    def dense_capacity(self) -> int:
        return self.allocator.size

    def alloc_to_lengths(self, *, req_pool_indices_cpu, target_seq_lens_cpu):
        pass

    def free(self, slot: int):
        self.started.discard(slot)
        self.shared[slot: slot + 1].fill_(0)
        self.stats["frees"] += 1
        self.write()

    def clear(self):
        self.started.clear()
        self.shared.zero_()

    def reset_allocator(self):
        pass

    def begin(self, forward_batch):
        """An extend: the prefix each request's first extend starts from is its shared prefix."""
        mode = forward_batch.forward_mode
        if not mode.is_extend() or mode.is_decode():
            return
        slots = forward_batch.req_pool_indices_cpu
        slots = (forward_batch.req_pool_indices if slots is None else slots).tolist()
        first = [(slot, int(prefix)) for slot, prefix in zip(slots, forward_batch.extend_prefix_lens_cpu)
                 if slot not in self.started]
        self.started.update(slots)
        if first:
            index = torch.tensor([s for s, _ in first], device=self.shared.device)
            self.shared[index] = torch.tensor([p for _, p in first], dtype=torch.int32, device=self.shared.device)
            self.stats["shared_starts"] += sum(p > 0 for _, p in first)

    def decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        """Read-once decode: the new token's K and V stored as the stock backend stores
        them, then attention over each request's whole row (its groups planned by
        device ops at the first layer of the forward)."""
        if save_kv_cache:
            self.tokens.set_kv_buffer(layer, KVWriteLoc.for_batch(forward_batch), k, v, layer.k_scale, layer.v_scale)
        slots = forward_batch.req_pool_indices
        req_to_token = self.pool.req_to_token
        if layer.layer_id == 0 or self.plan is None:
            leader, count, members = group_plan(dense_keys(req_to_token, slots, self.shared), self.members)
            self.plan = (leader.to(torch.int32), count, members)
        gqa = layer.tp_q_head_num // layer.tp_k_head_num
        out = self.attend(q.reshape(-1, gqa, layer.head_dim), self.tokens.get_key_buffer(layer.layer_id),
                          self.tokens.get_value_buffer(layer.layer_id), req_to_token, slots, forward_batch.seq_lens,
                          self.shared, self.plan, self.parts, layer.scaling)
        return out.reshape(q.size(0), -1)

    def used(self):
        self.stats["peak_used"] = max(self.stats["peak_used"], self.allocator.size - self.allocator.available_size())

    def write(self):
        if self.path:
            with open(self.path + ".tmp", "w") as f:
                json.dump(self.stats, f)
            os.replace(self.path + ".tmp", self.path)


def create(runner):
    """The stock FA3 backend with the dense state attached: its extends recorded, its
    decode read once under dms_read_once."""
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

    backend = ATTENTION_BACKENDS["fa3"](runner)
    hf = runner.model_config.hf_config
    share = DenseShare(runner, bool(getattr(hf, "dms_read_once", False)), bool(getattr(hf, "dms_fused", False)))
    runner.req_to_token_pool.attach_aux_cache(share)
    init = backend.init_forward_metadata

    def init_forward_metadata(forward_batch):
        init(forward_batch)
        share.begin(forward_batch)

    backend.init_forward_metadata = init_forward_metadata
    alloc = share.allocator.alloc

    def counted_alloc(*args, **kwargs):
        out = alloc(*args, **kwargs)
        share.used()
        return out

    share.allocator.alloc = counted_alloc
    if share.read_once:
        backend.forward_decode = share.decode
        # decode reads the rows during the whole forward: the scheduler's frees wait for it
        backend.shared_read_ends = lambda forward_mode: SharedReadEnds.UNKNOWN
    backend.dms_dense = share
    return backend


class DensePrivateCache(UnifiedRadixCache):
    """SGLang's radix cache, but a request that matches a prefix gets a copy of its
    K/V in tokens the request owns (freed with it, never inserted). Where SGLang's
    cache moves a request onto the tree's tokens (its checkpoint after an extend, for
    the positions the tree already holds), the tree's K/V are copied into the
    request's own tokens instead: the copies hold what a shared request reads."""

    def _copy(self, into: torch.Tensor, source: torch.Tensor):
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        for layer in range(pool.start_layer, pool.start_layer + pool.layer_num):
            for buffer in (pool.get_key_buffer(layer), pool.get_value_buffer(layer)):
                buffer[into] = buffer[source]

    def prefix_device_indices(self, req) -> torch.Tensor:
        path = super().prefix_device_indices(req)
        fresh = self.token_to_kv_pool_allocator.alloc(len(path))
        assert fresh is not None, "no room for a private copy of the prefix"
        self._copy(fresh, path)
        req.kv.cache_protected_len = 0
        req.dms_private = len(path)  # the prefix copied: the row holds the tree's values up to here
        return fresh

    def checkpoint(self, req, *, up_to: int, **kwargs) -> None:
        start = getattr(req, "dms_private", None)
        if start is None:
            return super().checkpoint(req, up_to=up_to, **kwargs)
        if req.finished():
            return
        key = RadixKey(req.full_untruncated_fill_ids[:up_to], req.extra_key, cache_salt=req.cache_salt)
        found = self.match_prefix(MatchPrefixParams(key=key))
        tree = self.path_device_indices(found.last_device_node)[:found.device_prefix_len]
        if len(tree) > start:
            own = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, start:len(tree)].long()
            if own.is_cuda:  # the forward in flight reads the row's current values
                torch.cuda.synchronize()
            self._copy(own, tree[start:].to(own.device))


def private_cache_factory(ctx):
    from sglang.srt.mem_cache.registry import create_unified_radix_cache

    return create_unified_radix_cache(ctx, cache_class=DensePrivateCache)
