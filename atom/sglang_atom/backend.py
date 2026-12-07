# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 'atom' attention backend: SGLang's forwards on sglang_atom.core.Memory.

The memory takes the KV budget SGLang sized for its own pool (which, under
this backend, allocates nothing), less its block tables, split into token
slots and list pages, and hangs off ReqToTokenPool as its aux cache: SGLang's
allocation of a forward charges the forward's worst case to the memory's
ledger (refused before launch if even a fresh read of the pool cannot take
it), and a request's memory returns when SGLang frees its slot (finish, abort,
retraction) and all of it on a cache flush. SGLang's capacity is the memory's
in dense tokens (sglang_atom.allocator). Decode attention is SGLang's FA3 at
page size 1 over the rows' token slots, the page table the engine's Triton
kernel, the step's index work one compiled graph (atom.engine.decode.decode_step,
compiled); elsewhere all are torch. The model passes the decision feature and
the key logit as RadixAttention keywords.

Decode runs under SGLang's CUDA graphs: its plan is built inside the graph
from the batch's request slots and positions, a padded lane (request slot 0)
leaves the memory as it was. The scheduler's own memory work (frees, reads of
the ledger) runs on its stream, so the backend declares its reads of shared
state unaudited: SGLang's overlap scheduler then fences that work behind the
whole forward in flight.

With ATOM_CENSUS set (tests), the memory's census runs before every
ATOM_CENSUS_EVERY-th forward and at idle, and the accounting events are
written as JSON to that path.

Prompt sharing (sglang_atom.prefix_cache; the model config's dms_share = n, the
most requests one prompt checkpoint serves, set by plugin.server_args):
checkpoints take request slots of their own, and the list pages hold n + 1
entries per token slot (a prompt's slots listed by its checkpoint and held by
each request forked from it). dms_read_once holds each group's prompt
group-major and reads it once per decode step (atom.engine.share; the attention
atom.engine.fused's kernels on CUDA); the checkpoints' bucket starts sit in the KV
budget, the attention buffers, like the page tables, outside it.
dms_private_forks copies a prompt's K/V into each fork instead (the reference
sharing is checked against).

Fused (the model config's dms_fused, set by plugin.server_args(fused=True)): each
decode layer is the fused step, attention and merge (atom.engine.fused), and the
model passes the key gate's projection (dms_gate) in place of the key logit.
"""

import json
import os

import torch
from atom.engine.decode import compiled_graphs, table_cols
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend, SharedReadEnds
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang_atom.allocator import AtomTokenAllocator
from sglang_atom.core import Memory, Rule, pool_sizes


def _memory_saver_enabled() -> bool:
    """SGLang's enable_memory_saver (off outside an SGLang process, where none is published)."""
    try:
        return bool(get_exec().features.enable_memory_saver)
    except ValueError:
        return False


class _Census:
    """The census and the accounting events of one scheduler process; a
    violation before a forward raises there. Requests are named by SGLang's rids:
    those that held memory, and those between chunks of their prompt."""

    def __init__(self, path: str, every: int, memory: Memory, requests):
        self.path, self.every, self.memory, self.requests = path, every, memory, requests
        self.partial, self.rids = {}, {}  # request slot -> rid: between prompt chunks; holding memory
        self.retracting, self.idle_at = False, None
        self.stats = dict(capacity=memory.pool.num_slots // memory.unit, unit=memory.unit, slots=memory.pool.num_slots,
                          pages=memory.pool.num_pages, checks=0, violations=[], forwards=0, peak_running=0,
                          running_sum=0, peak_dense=0, peak_used=0, frees=0, partial=[], partial_freed=[], held=[],
                          refusals=0, retract_frees=0, min_retract_gain=None, guard=0, reads=0, parks=0,
                          decodes_beside_chunks=0, decode_lanes={}, replays=0, forward_streams=[], free_streams=[],
                          idle=None)
        self.cuda = memory.pool.k.is_cuda

    def _stream(self, key: str):
        """The CUDA stream this work is issued on (the overlap scheduler frees on its own)."""
        if self.cuda:
            stream = torch.cuda.current_stream().cuda_stream
            if stream not in self.stats[key]:
                self.stats[key].append(stream)

    def forward(self, batch, dense: dict, replay: bool = False):
        st, mode = self.stats, batch.forward_mode
        st["forwards"] += 1
        st["replays"] += replay
        self._stream("forward_streams")
        st["peak_running"] = max(st["peak_running"], len(dense))
        st["running_sum"] += len(dense)
        st["peak_dense"] = max(st["peak_dense"], sum(dense.values()))
        self.retracting = False
        found, partial = [], dict(self.partial)
        if mode.is_decode():
            lanes = str(batch.req_pool_indices.shape[0])  # a captured graph's size when padded
            st["decode_lanes"][lanes] = st["decode_lanes"].get(lanes, 0) + 1
            # the batch's slots only when the host holds them: reading them from the device would
            # serialize the overlap scheduler (a decode on freed memory shows in the census as
            # memory held by a slot that is not live)
            cpu = getattr(batch, "req_pool_indices_cpu", None)
            slots = set() if cpu is None else set(cpu.tolist())
            slots.discard(0)  # SGLang's padding slot, the padded lanes of a graph's batch
            if not slots <= self.memory.live:
                found.append(f"requests: decoding slots {sorted(slots - self.memory.live)} hold no memory")
            st["decodes_beside_chunks"] += bool(self.partial)
        elif mode.is_extend():
            slots = (batch.req_pool_indices if batch.req_pool_indices_cpu is None else batch.req_pool_indices_cpu).tolist()
            for slot, rid, prefix, count, full in zip(slots, batch.rids, batch.extend_prefix_lens_cpu,
                                                      batch.extend_seq_lens_cpu, batch.orig_seq_lens.tolist()):
                if self.rids.get(slot) != rid:
                    st["held"].append(rid)
                self.rids[slot] = rid
                if prefix + count < full:
                    self.partial[slot] = rid
                else:
                    self.partial.pop(slot, None)
        st["partial"] = sorted(self.partial.values())
        if found or st["forwards"] % self.every == 0:
            found += self.check("forward")
        elif partial != self.partial:
            self.write()  # a request starts or ends its chunks: aborts are aimed with this
        if found:
            raise RuntimeError(f"atom census before forward {st['forwards']}: {found}")

    def free(self, slot: int, gain: int):
        st = self.stats
        st["frees"] += 1
        self._stream("free_streams")
        self.rids.pop(slot, None)
        if slot in self.partial:
            st["partial_freed"].append(self.partial.pop(slot))
            st["partial"] = sorted(self.partial.values())
        if self.retracting:
            st["retract_frees"] += 1
            st["min_retract_gain"] = gain if st["min_retract_gain"] is None else min(st["min_retract_gain"], gain)

    def refused(self):
        self.stats["refusals"] += 1
        self.retracting = True

    def guarded(self):
        self.stats["guard"] += 1
        self.write()

    def check(self, where: str) -> list[str]:
        found = self.memory.census(self.requests.free_slots)
        self.stats["checks"] += 1
        self.stats["peak_used"] = max(self.stats["peak_used"], self.memory.pool.num_slots - self.memory.pool.free_slots())
        if found and len(self.stats["violations"]) < 20:
            self.stats["violations"].append(f"{where} {self.stats['forwards']}: {found}")
        self.write()
        return found

    def idle(self) -> list[str]:
        if self.idle_at == self.memory.ledger.changes:
            return []
        self.idle_at = self.memory.ledger.changes
        found = self.check("idle")
        ledger = self.memory.ledger
        self.stats["idle"] = dict(free_slots=ledger.free, entries=ledger.used, free_pages=self.memory.pool.free_pages(),
                                  live=len(self.memory.live), forwards=self.stats["forwards"], frees=self.stats["frees"],
                                  violations=found)
        self.write()
        return found

    def write(self):
        self.stats["reads"] = self.memory.reads
        self.stats["share"] = dict(self.memory.stats, live_checkpoints=len(self.memory.checkpoints))
        self.stats["compiled_graphs"] = compiled_graphs()
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.stats, f)
        os.replace(self.path + ".tmp", self.path)


class _SlotMemory:
    """ReqToTokenPool's aux cache contract over the memory."""

    def __init__(self, memory: Memory, requests, census: _Census | None):
        self.memory, self.requests, self.census = memory, requests, census
        self.dense = {}  # request slot -> the dense tokens SGLang allocated it
        self.idle_at = None

    @property
    def dense_capacity(self) -> int:
        return self.memory.pool.num_slots // self.memory.unit

    def alloc_to_lengths(self, *, req_pool_indices_cpu, target_seq_lens_cpu):
        """A forward's worst case: each request's growth over what it was allocated
        (a request matched to a prompt checkpoint grows from the checkpoint, and its
        fork takes the checkpoint's list entries, and slots too when private)."""
        memory = self.memory
        targets = dict(zip(req_pool_indices_cpu.tolist(), target_seq_lens_cpu.tolist()))
        memory.host_slots = list(targets)  # for begin_host: SGLang gives a decode forward's slots on the device only
        forks = {req.kv.req_pool_idx: ck for req, ck in memory.pending if req.kv.req_pool_idx in targets}
        memory.pending.clear()
        grow = [target - (forks[slot].length if slot in forks else self.dense.get(slot, 0))
                for slot, target in targets.items()]
        assert min(grow, default=0) >= 0, (targets, self.dense)
        entries = sum(ck.entries for ck in forks.values())
        try:
            memory.reserve(sum(grow), slots=entries if memory.private_forks else 0, entries=entries)
        except RuntimeError:
            if self.census is not None:
                self.census.guarded()
            raise
        for slot, ck in forks.items():
            memory.claim(slot, ck)
        self.dense.update(targets)

    def free(self, slot: int):
        before = None if self.census is None else self.memory.pool.free_slots()
        self.memory.free(slot)
        self.dense.pop(slot, None)
        if self.census is not None:
            self.census.free(slot, self.memory.pool.free_slots() - before)

    def clear(self):
        self.memory.clear()
        self.dense.clear()

    def reset_allocator(self):
        pass

    def idle_violations(self) -> list[str]:
        memory = self.memory
        if memory.paused:  # released: nothing on the device to check (it was cleared)
            return []
        if not memory.ledger.exact:
            memory.refresh()
        if self.census is not None:
            return self.census.idle()
        if self.idle_at == memory.ledger.changes:
            return []
        if memory.checkpoints:  # prompt checkpoints kept for later requests: the full census
            found = memory.census(self.requests.free_slots)
            self.idle_at = memory.ledger.changes if not found else None
            return found
        ledger, pool = memory.ledger, memory.pool
        state = (sorted(memory.live), ledger.free, ledger.used, pool.free_pages())
        if state != ([], pool.num_slots, 0, pool.num_pages):
            return [f"atom memory at idle (live slots, free slots, entries, free pages) {state}, expected "
                    f"{([], pool.num_slots, 0, pool.num_pages)}"]
        self.idle_at = ledger.changes
        return []


class AtomAttnBackend(AttentionBackend):
    def __init__(self, model_runner):
        super().__init__()
        config = model_runner.model_config
        rule = Rule.from_config(config.hf_config)
        assert get_parallel().attn_tp_size == 1 and model_runner.pp_group.world_size == 1, "one GPU, no parallelism"
        assert model_runner.kv_cache_dtype == model_runner.dtype, "the memory holds K and V in the model dtype"
        allocator = model_runner.token_to_kv_pool_allocator
        assert isinstance(allocator, AtomTokenAllocator), f"the dms backend needs its allocator, not {type(allocator)}"
        layers, kv_heads, head_dim = config.num_hidden_layers, config.get_num_kv_heads(1), config.head_dim
        dtype, cuda = model_runner.dtype, str(model_runner.device).startswith("cuda")
        pool = model_runner.req_to_token_pool
        hf = config.hf_config
        share = int(getattr(hf, "dms_share", 0) or 0)
        sharing = dict(share=share, read_once=bool(getattr(hf, "dms_read_once", False)),
                       private_forks=bool(getattr(hf, "dms_private_forks", False)),
                       gqa=config.num_attention_heads // kv_heads)
        rows = (pool.size + 1 + (pool.size if share else 0)) * layers * kv_heads  # checkpoints take slots of their own
        cols = table_cols(config.context_len, rule.window, rule.page_size)
        budget = model_runner.max_total_num_tokens * layers * kv_heads * 2 * head_dim * dtype.itemsize
        # the block tables, row lengths and heads (int32), read once the checkpoints' bucket starts;
        # the decode plan and page tables, like SGLang's own CUDA-graph buffers, sit outside the KV budget
        budget -= rows * (cols + 2) * 4
        if share and sharing["read_once"]:
            budget -= pool.size * layers * kv_heads * (rule.window + 2) * 4
        attend = table_of = None
        if cuda:
            from atom.engine.triton_scan import page_table_triton
            from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache

            attend, table_of = flash_attn_with_kvcache, page_table_triton
            if sharing["read_once"]:
                from atom.engine import fused as fused_engine

                sharing.update(attend_group=fused_engine.attend)
        num_slots, num_pages = pool_sizes(budget, head_dim, dtype, rule, rows=rows,
                                          entries_per_slot=share + 1 if share else 1)
        # all of it in SGLang's KV region: released and resumed with SGLang's own pool (the
        # plugin's hooks keep it unread while released and rebuild it on resume)
        saver = TorchMemorySaverAdapter.create(enable=_memory_saver_enabled())
        with saver.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.memory = Memory(
                rule, num_layers=layers, kv_heads=kv_heads, head_dim=head_dim, num_pages=num_pages, num_slots=num_slots,
                max_requests=pool.size, max_context_length=config.context_len, dtype=dtype, device=model_runner.device,
                attend=attend, compiled=True, **({"table_of": table_of} if cuda else {}), **sharing,
                fused=bool(getattr(hf, "dms_fused", False)),
                prefill_chunk=getattr(getattr(model_runner, "server_args", None), "chunked_prefill_size", None))
        path = os.environ.get("ATOM_CENSUS")
        census = _Census(path, int(os.environ.get("ATOM_CENSUS_EVERY", "1")), self.memory, pool) if path else None
        self.aux = _SlotMemory(self.memory, pool, census)
        pool.attach_aux_cache(self.aux)
        allocator.bind(self.aux)
        if getattr(hf, "dms_chunk_admission", False):
            allocator.by_chunk = False

    def init_forward_metadata(self, forward_batch):
        """Eager: the host metadata, then a decode batch's plan."""
        self._host_metadata(forward_batch, replay=False)
        self.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        """The host metadata before a graph's capture (dummy lanes on the padding slot,
        no census) and before each replay."""
        if in_capture:
            self.memory.begin_host(forward_batch)
        else:
            self._host_metadata(forward_batch, replay=True)

    def _host_metadata(self, forward_batch, replay: bool):
        if self.aux.census is not None:
            self.aux.census.forward(forward_batch, self.aux.dense, replay)
        self.memory.begin_host(forward_batch)

    def init_forward_metadata_in_graph(self, forward_batch):
        """A decode batch's plan by device ops: recorded at capture, rerun by each replay."""
        if forward_batch.forward_mode.is_decode():
            self.memory.plan_decode(forward_batch.req_pool_indices, forward_batch.positions)

    def shared_read_ends(self, fm):
        return SharedReadEnds.UNKNOWN

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self.memory.extend(layer.layer_id, q, k, v, kwargs.get("dms_feature"), kwargs.get("dms_key_logit"),
                                  layer.scaling)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self.memory.decode(layer.layer_id, q, k, v, kwargs.get("dms_feature"), kwargs.get("dms_key_logit"),
                                  layer.scaling, gate=kwargs.get("dms_gate"))

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """The decode buffers are the memory's, sized for every request slot."""
        assert max_bs * self.memory.kv_heads <= self.memory.decode_rows.numel(), (max_bs, self.memory.decode_rows.numel())

    def get_cuda_graph_seq_len_fill_value(self):
        return 1
