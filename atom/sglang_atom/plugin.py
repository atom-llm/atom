# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plugin's registration in an SGLang process and the server arguments it needs.

`environment()` names the plugin's model package to SGLang
(SGLANG_EXTERNAL_MODEL_PACKAGE, read in every SGLang process when its model
registry is imported); importing that package runs `install()`, which registers
the 'atom' attention backend and prefix cache and, while it is the configured
backend, makes the stock KV pool allocate nothing (the backend holds the memory)
and SGLang's token allocator the memory's (sglang_atom.allocator). `server_args()`
gives the Engine / ServerArgs keywords: the backend, the student's architecture
(extracted students carry none), the features the plugin does not serve turned
off, decode CUDA graphs and the overlap scheduler on request, and prompt sharing
(the 'atom' prefix cache) on request. `dense_server_args()` gives them for a model
without compression on the 'atom_dense' backend (sglang_atom.dense), registered
here with its reference prefix cache 'atom_private'. Every scheduler process prints its memory
once per sampling round (`memory_report`). With ATOM_STEP_LOG set (timing), every model
forward of an SGLang process is logged with its start time. SGLang's watchdogs
dump every thread's Python stack of the process they watch (py-spy may not attach).
"""

import json
import os
import sys

ARCH = "Qwen3AtomForCausalLM"
BACKEND = "atom"
DENSE = "atom_dense"  # a model without compression on SGLang's memory (sglang_atom.dense)
PRIVATE = "atom_private"  # SGLang's radix cache copying a matched prefix (the dense sharing reference)
MODEL_PACKAGE = "sglang_atom.models"
# a one-shot student on the multi-window path: its gate decides once, nothing is scored
GATE_ONLY = dict(dms_multi_window_enabled=True, dms_multi_window_gate_only=True, dms_multi_window_scorer=None)

_installed = False


def environment():
    """Name the model package to this process and every SGLang process it spawns."""
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = MODEL_PACKAGE
    if "sglang.srt.models.registry" in sys.modules:  # imported before the variable was set
        from sglang.srt.models.registry import ModelRegistry, import_model_classes

        ModelRegistry.models.update(import_model_classes(MODEL_PACKAGE))


def install():
    """Register the 'atom' attention backend and, while it is the configured backend,
    the no-op KV pool and the memory's token allocator (idempotent). Fails on the
    SGLang checks that read KV memory through token ids: they count dense
    allocations, which the memory does not hold."""
    global _installed
    from sglang.srt.environ import envs

    assert envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get() == 0, "SGLang's busy memory check must be off"
    assert not envs.SGLANG_CHECK_KV_PAGE_INVARIANTS.get(), "SGLang's KV page invariant check must be off"
    # the glue graph would capture the backend's host metadata (begin, the census) into a graph
    assert not envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get(), "SGLang's metadata glue graph must be off"
    if _installed:
        return
    from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES, add_attention_backend_choices
    from sglang.srt.layers.attention.attention_registry import register_attention_backend
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt import runtime_context
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool

    @register_attention_backend(BACKEND)
    def create_dms_backend(runner):
        from sglang_atom.backend import AtomAttnBackend

        return AtomAttnBackend(runner)

    from sglang.srt.mem_cache.registry import get_radix_cache_factory, register_radix_cache_backend

    if get_radix_cache_factory(BACKEND) is None:
        def create_dms_prefix_cache(ctx):
            from sglang_atom.prefix_cache import factory

            return factory(ctx)

        register_radix_cache_backend(BACKEND, create_dms_prefix_cache)

    @register_attention_backend(DENSE)
    def create_dms_dense_backend(runner):
        from sglang_atom.dense import create

        return create(runner)

    if get_radix_cache_factory(PRIVATE) is None:
        def create_private_cache(ctx):
            from sglang_atom.dense import private_cache_factory

            return private_cache_factory(ctx)

        register_radix_cache_backend(PRIVATE, create_private_cache)

    add_attention_backend_choices([b for b in (BACKEND, DENSE) if b not in ATTENTION_BACKEND_CHOICES])
    resolve = KVCacheConfigurator._resolve_kv_pool_class

    def resolve_kv_pool_class(self, *, kind, default):
        cls = resolve(self, kind=kind, default=default)
        return NoOpMHATokenToKVPool if kind == "mha" and BACKEND in runtime_context.attention_backends() else cls

    KVCacheConfigurator._resolve_kv_pool_class = resolve_kv_pool_class
    build = KVCacheConfigurator._build_token_to_kv_pool_allocator

    def build_token_to_kv_pool_allocator(self, *, sizes, token_to_kv_pool, token_to_kv_pool_allocator, **kwargs):
        if BACKEND in runtime_context.attention_backends() and token_to_kv_pool_allocator is None:
            from sglang_atom.allocator import AtomTokenAllocator

            return AtomTokenAllocator(sizes.max_total_num_tokens, self.kv_cache_dtype, self.device, token_to_kv_pool)
        return build(self, sizes=sizes, token_to_kv_pool=token_to_kv_pool,
                     token_to_kv_pool_allocator=token_to_kv_pool_allocator, **kwargs)

    KVCacheConfigurator._build_token_to_kv_pool_allocator = build_token_to_kv_pool_allocator
    _hook_memory_occupation()
    _hook_memory_report()
    _hook_chunk_admission()
    if os.environ.get("ATOM_STEP_LOG"):
        _log_steps(os.environ["ATOM_STEP_LOG"])
    _dump_stacks_on_watchdog()
    _installed = True


def _hook_memory_occupation():
    """SGLang's release and resume of the KV cache (release_memory_occupation) also cover the
    'atom' memory, which lives in SGLang's KV region: while released it is not read (the
    release's flush clears its host side, the device side is gone), and on resume every
    device tensor is rebuilt as constructed, at the same addresses."""
    import torch
    from sglang.srt.constants import GPU_MEMORY_ALL_TYPES, GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as Updater

    release, resume = Updater.release_memory_occupation, Updater.resume_memory_occupation

    def memory_of(updater, recv_req):
        memory = getattr(updater.tp_worker.model_runner.attn_backend, "memory", None)
        return memory if GPU_MEMORY_TYPE_KV_CACHE in (recv_req.tags or GPU_MEMORY_ALL_TYPES) else None

    def release_memory_occupation(self, recv_req):
        memory_report(self.tp_worker.model_runner)  # the round's, before its memory is gone
        memory = memory_of(self, recv_req)
        if memory is not None:
            memory.paused = True
        try:
            return release(self, recv_req)
        except BaseException:
            if memory is not None:
                memory.paused = False
            raise

    def resume_memory_occupation(self, recv_req):
        out = resume(self, recv_req)
        memory = memory_of(self, recv_req)
        if memory is not None:
            memory.paused = False
            memory.reinit()
            if memory.pool.k.is_cuda:
                torch.cuda.synchronize()
        return out

    Updater.release_memory_occupation = release_memory_occupation
    Updater.resume_memory_occupation = resume_memory_occupation


def _hook_chunk_admission():
    """Admission by chunk (sglang_atom.allocator), where SGLang decides outside the
    prefill budget; each hook passes through with the rule off. A request's longest
    input is the context, not the pool counted uncompressed; and a prompt longer than
    a chunk that ignores its end-of-sequence token is admitted on the budget's path
    (SGLang's path for such requests needs the whole prompt free)."""
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.tp_worker import TpModelWorker

    info, add = TpModelWorker.get_worker_info, PrefillAdder.add_one_req

    def get_worker_info(self):
        out = info(self)
        if getattr(self.model_config.hf_config, "dms_chunk_admission", False):
            longest = self.model_config.context_len - 1
            out = (*out[:4], longest, longest - 5, *out[6:])
        return out

    def add_one_req(self, req, *args, **kwargs):
        allocator, params = self.token_to_kv_pool_allocator, req.sampling_params
        chunk = allocator.memory.prefill_chunk if getattr(allocator, "by_chunk", None) is not None else None
        if not (chunk and params.ignore_eos and len(req.full_untruncated_fill_ids) - req.prefix_len > chunk):
            return add(self, req, *args, **kwargs)
        params.ignore_eos = False
        try:
            return add(self, req, *args, **kwargs)
        finally:
            params.ignore_eos = True

    TpModelWorker.get_worker_info, PrefillAdder.add_one_req = get_worker_info, add_one_req


def _round(runner) -> dict:
    if not hasattr(runner, "dms_round"):
        runner.dms_round = dict(round=0, live=0, capacity=0, decoding=0, busy=False)
    return runner.dms_round


def memory_report(runner):
    """Print the sampling round's memory, once, after the round's batches (at idle or
    before a release of the KV region, whichever comes first):

        ATOM MEMORY round <r>: KV in use peak <X> GiB of <Y> GiB reserved (...); SGLang live
        tokens peak <t> of <T> (<G> GiB)[; decode reads kept <k> dense <d> over <s> request steps
        (ratio <r>)]; torch allocated idle <a> peak <p> reserved peak <q> GiB; decode batch peak <b> requests

    Y is the KV region the memory fraction reserved, X what the memory used of it at its
    peak. On SGLang's memory (dense): its token pool at the K/V bytes per token, and its
    live tokens at their peak over the round's batches (the pool less its free and evictable
    tokens, as SGLang's own pool statistics count them). On the 'atom' memory: its token slots
    and list pages with its block tables, and those in use at their peak (the free stacks'
    low-water marks, kept on the device) with the tables. SGLang's live tokens of its token
    capacity T are printed for every arm, in GiB as that share of Y (on the 'atom' memory, from
    the allocator's conservative ledger). The torch allocator's figures (CUDA) are the
    process's: allocated at idle, allocated and reserved at their peaks over the round."""
    import torch

    state = _round(runner)
    if not state["busy"]:
        return
    state["busy"], state["round"] = False, state["round"] + 1
    gib, live, capacity = 2 ** 30, state["live"], max(state["capacity"], 1)
    memory = getattr(runner.attn_backend, "memory", None)
    if memory is not None:
        pool = memory.pool
        slots, pages = pool.in_use_peak()
        slot_bytes, page_bytes = pool.bytes_per()
        fixed = sum(t.numel() * t.element_size() for t in (memory.tables, memory.lengths, memory.heads,
                                                            getattr(memory, "starts", None)) if t is not None)
        used = slots * slot_bytes + pages * page_bytes + fixed
        reserved = pool.num_slots * slot_bytes + pool.num_pages * page_bytes + fixed
        detail = (f"token slots {slots} of {pool.num_slots}, list pages {pages} of {pool.num_pages}, "
                  f"block tables {fixed / gib:.2f} GiB")
    else:
        config = runner.model_config
        per_token = (2 * config.num_hidden_layers * config.get_num_kv_heads(1) * config.head_dim
                     * torch.empty((), dtype=runner.kv_cache_dtype).element_size())
        used, reserved, detail = live * per_token, capacity * per_token, f"tokens {live} of {capacity}"
    line = (f"ATOM MEMORY round {state['round']}: KV in use peak {used / gib:.2f} GiB of {reserved / gib:.2f} GiB "
            f"reserved ({detail}); SGLang live tokens peak {live} of {capacity} ({live / capacity * reserved / gib:.2f} GiB)")
    if memory is not None:
        line += memory.reads_line()
    if torch.cuda.is_available():
        line += (f"; torch allocated idle {torch.cuda.memory_allocated() / gib:.2f} peak "
                 f"{torch.cuda.max_memory_allocated() / gib:.2f} reserved peak {torch.cuda.max_memory_reserved() / gib:.2f} GiB")
    line += f"; decode batch peak {state['decoding']} requests"  # last: the sampler profile parses what precedes it
    state["live"] = state["decoding"] = 0
    print(line, flush=True)


def _hook_memory_report():
    """SGLang's live tokens taken at every batch run (a round starts at its first batch,
    the 'atom' memory's low-water marks and the torch allocator's peaks restart there), and
    the round's memory_report printed once the scheduler is fully idle (the release hook
    prints it otherwise)."""
    import torch
    from sglang.srt.managers.scheduler import Scheduler

    run_batch, on_idle = Scheduler.run_batch, Scheduler.on_idle

    def counted_run_batch(self, batch, *args, **kwargs):
        state = _round(self.tp_worker.model_runner)
        allocator = self.token_to_kv_pool_allocator
        if getattr(allocator, "by_chunk", None) is not None:  # admission by chunk: the requests that hold memory
            seen = [*allocator.holders, *self.running_batch.reqs, *(batch.reqs if batch is not None else ()), self.chunked_req]
            allocator.holders = list({id(r): r for r in seen if r is not None and not r.finished()}.values())
            allocator.by_chunk = allocator.by_chunk and self.chunked_req is not None
        if not state["busy"]:
            state["busy"] = True
            memory = getattr(self.tp_worker.model_runner.attn_backend, "memory", None)
            if memory is not None:
                memory.pool.mark()
                memory.reset_reads()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        out = run_batch(self, batch, *args, **kwargs)
        state["live"] = max(state["live"], self.pool_stats_observer.get_pool_stats().full_num_used)
        if batch is not None and batch.forward_mode.is_decode():
            state["decoding"] = max(state["decoding"], len(batch.reqs))
        state["capacity"] = self.max_total_num_tokens
        return out

    def reporting_on_idle(self):
        on_idle(self)
        runner = self.tp_worker.model_runner
        memory = getattr(runner.attn_backend, "memory", None)
        if _round(runner)["busy"] and not (memory is not None and memory.paused) and self.is_fully_idle():
            memory_report(runner)

    Scheduler.run_batch = counted_run_batch
    Scheduler.on_idle = reporting_on_idle


def _dump_stacks_on_watchdog():
    """SGLang's watchdogs (the soft one's every soft_watchdog_timeout, the hard one's
    before it stops the server) dump every thread's Python stack of this process to
    stderr, the stuck scheduler's among them, then try py-spy, which may not attach."""
    import faulthandler

    import sglang.srt.utils.watchdog as watchdog

    pyspy = watchdog.pyspy_dump_schedulers

    def dump():
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        pyspy()

    watchdog.pyspy_dump_schedulers = dump


def _log_steps(path: str):
    """Every model forward of this process, any backend, appended to `path` as
    "<host time> <forward mode> <batch size>" when it starts (timing)."""
    import time

    from sglang.srt.model_executor.model_runner import ModelRunner

    forward = ModelRunner.forward

    def logged(self, forward_batch, *args, **kwargs):
        with open(path, "a") as f:
            f.write(f"{time.perf_counter()} {forward_batch.forward_mode.name} {forward_batch.batch_size}\n")
        return forward(self, forward_batch, *args, **kwargs)

    ModelRunner.forward = logged


def server_args(model_path: str, gate_only: bool = False, graphs: bool = False, overlap: bool = False,
                share: int = 0, read_once: bool = False, private_forks: bool = False, fused: bool = False,
                model_overrides: dict | None = None, **overrides) -> dict:
    """Engine / ServerArgs keywords for a student: `overrides` plus what the plugin
    sets (SGLang's radix tree, mixed chunks, priority scheduling, speculative
    decoding, prefill CUDA graphs and the autotune warmup off, the stock pool's
    page size 1, no remote code; decode CUDA graphs with `graphs`, the overlap
    scheduler with `overlap`); gate_only loads a one-shot student on the
    multi-window path. `share` = n > 0: prompt sharing through the 'atom' prefix
    cache, a checkpoint serving at most n requests (SGLang's n samples of a prompt),
    with `read_once` each group holding its prompt group-major (atom.engine.share)
    and decode reading it once per step, with
    `private_forks` each request copying the prompt's K/V (a reference). `fused`:
    decode on the fused kernels (atom.engine.fused: the same memory in three launches
    a layer, the key gate's RMSNorm in one). `model_overrides`: further config keys
    of the served model (a fixed rule's window and sinks, the SWA baseline).
    max_running_requests (in `overrides`, or SGLang's own count without it) sizes the
    memory's block tables, which come out of the KV budget, and its decode buffers."""
    assert share > 0 or not (read_once or private_forks), "read_once and private_forks need share"
    config = {"architectures": [ARCH], **(GATE_ONLY if gate_only else {})}
    if share:
        config.update(dms_share=share, dms_read_once=read_once, dms_private_forks=private_forks)
    if fused:
        config["dms_fused"] = True
    if model_overrides:
        clash = sorted(k for k in model_overrides if k in config)
        assert not clash, f"the plugin sets {clash}"
        config.update(model_overrides)
    forced = dict(
        model_path=model_path, attention_backend=BACKEND, trust_remote_code=False,
        json_model_override_args=json.dumps(config), radix_cache_backend=BACKEND if share else None,
        disable_radix_cache=True, disable_overlap_schedule=not overlap, enable_mixed_chunk=False,
        enable_priority_scheduling=False, speculative_algorithm=None, disable_cuda_graph=not graphs,
        disable_prefill_cuda_graph=True, disable_decode_cuda_graph=not graphs, page_size=1,
        disable_flashinfer_autotune=True)  # its warmup forward runs dummy requests through the attention
    clash = sorted(k for k in overrides if k in forced and overrides[k] != forced[k])
    assert not clash, f"the plugin sets {clash}"
    return {**overrides, **forced}


def dense_server_args(model_path: str, graphs: bool = False, overlap: bool = False, read_once: bool = False,
                      private: bool = False, fused: bool = False, **overrides) -> dict:
    """Engine / ServerArgs keywords for a model without compression on the 'atom_dense'
    backend: SGLang's radix cache on (with `private`, the copying 'atom_private' one),
    decode read once with `read_once`; mixed chunks, priority scheduling, speculative
    decoding and prefill CUDA graphs off, page size 1, decode CUDA graphs with
    `graphs`, the overlap scheduler with `overlap`; `fused`: read once in one launch
    and a merge (atom.engine.fused.attend_dense_once)."""
    forced = dict(
        model_path=model_path, attention_backend=DENSE, trust_remote_code=False,
        json_model_override_args=json.dumps({"dms_read_once": read_once, **({"dms_fused": True} if fused else {})}),
        disable_radix_cache=False,
        radix_cache_backend=PRIVATE if private else None, disable_overlap_schedule=not overlap,
        enable_mixed_chunk=False, enable_priority_scheduling=False, speculative_algorithm=None,
        disable_cuda_graph=not graphs, disable_prefill_cuda_graph=True, disable_decode_cuda_graph=not graphs,
        page_size=1, disable_flashinfer_autotune=True)
    clash = sorted(k for k in overrides if k in forced and overrides[k] != forced[k])
    assert not clash, f"the plugin sets {clash}"
    return {**overrides, **forced}
