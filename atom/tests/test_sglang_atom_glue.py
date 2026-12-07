# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plugin's SGLang glue against SGLang itself, on the CPU (skipped without
SGLang): the model package resolves through SGLang's external-model registry and
config path for both students (the architecture and gate-only overrides applied,
the eviction keys kept, the inference rule the HF model's); the 'atom' backend, the
no-op pool and the memory's token allocator are registered, and SGLang checks
that read memory through token ids refused; the backend, built on SGLang's
ReqToTokenPool, serves SGLang's ForwardMode dispatch equal to the core and hands
a request's pages back when SGLang frees its slot; SGLang's capacity hooks
(allocation charges, decode check, prefill budget, idle check) answer from the
memory, refuse what it cannot take, and the census flags a corrupted pool."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang.srt.server_args")

from sglang_atom import plugin  # noqa: E402
from sglang_atom.core import Memory, Rule, pool_sizes  # noqa: E402
from test_sglang_atom_core import Mode  # noqa: E402
from helpers import STUDENTS, TINY, real_config  # noqa: E402
from utils import ignore_flex_attention_warnings  # noqa: E402

SHAPE = dict(TINY, head_dim=128)


def student_dir(tmp_path: Path, arm: str) -> Path:
    """A student directory as extracted (no architectures, the one-shot student's own
    config), shrunk to the tiny shape."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(STUDENTS[arm], "config.json")
    if not isinstance(path, str):
        pytest.skip(f"{STUDENTS[arm]} config.json is not in the local Hub cache")
    cfg = {**json.loads(Path(path).read_text()), **SHAPE}
    cfg["layer_types"] = cfg["layer_types"][: SHAPE["num_hidden_layers"]]
    cfg.pop("architectures", None)
    d = tmp_path / arm
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def model_config(tmp_path, arm, monkeypatch):
    from sglang.srt.configs.model_config import ModelConfig

    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "")  # restored after the test
    plugin.environment()
    kw = plugin.server_args(str(student_dir(tmp_path, arm)), gate_only=arm == "sw", max_running_requests=4)
    return ModelConfig(model_path=kw["model_path"], trust_remote_code=False, model_override_args=kw["json_model_override_args"])


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_model_package_resolves_through_sglang(tmp_path, arm, monkeypatch):
    from sglang.srt.model_loader.utils import get_model_architecture

    config = model_config(tmp_path, arm, monkeypatch)
    cls, arch = get_model_architecture(config)
    assert (cls.__name__, arch, cls.__module__) == (plugin.ARCH, plugin.ARCH, "sglang_atom.models.qwen3_atom")
    expected = {**real_config(arm), **SHAPE}
    assert Rule.from_config(config.hf_config) == Rule.from_config(expected)
    assert (Rule.from_config(config.hf_config).tau, Rule.from_config(config.hf_config).gate_only) == (0.1, arm == "sw")
    assert (config.head_dim, config.get_num_kv_heads(1), config.context_len) == (128, 2, expected["max_position_embeddings"])


def test_backend_and_pool_are_registered(monkeypatch):
    from sglang.srt import runtime_context
    from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool, NoOpMHATokenToKVPool

    plugin.install()
    plugin.install()  # idempotent
    assert plugin.BACKEND in ATTENTION_BACKENDS and ATTENTION_BACKEND_CHOICES.count(plugin.BACKEND) == 1
    resolve = KVCacheConfigurator._resolve_kv_pool_class
    monkeypatch.setattr(runtime_context, "attention_backends", lambda: (plugin.BACKEND, plugin.BACKEND))
    assert resolve(None, kind="mha", default=MHATokenToKVPool) is NoOpMHATokenToKVPool
    assert resolve(None, kind="mla", default=MLATokenToKVPool) is MLATokenToKVPool
    from sglang_atom.allocator import AtomTokenAllocator

    configurator = SimpleNamespace(kv_cache_dtype=torch.float32, device="cpu")
    allocator = KVCacheConfigurator._build_token_to_kv_pool_allocator(
        configurator, sizes=SimpleNamespace(max_total_num_tokens=100), token_to_kv_pool=None, is_dsv4_model=False,
        req_to_token_pool=None, token_to_kv_pool_allocator=None)
    assert isinstance(allocator, AtomTokenAllocator) and allocator.size == 100 and allocator.page_size == 1
    assert torch.equal(allocator.alloc(3), torch.zeros(3, dtype=torch.int64))  # virtual ids: the padding slot
    monkeypatch.setattr(runtime_context, "attention_backends", lambda: ("fa3", "fa3"))
    assert resolve(None, kind="mha", default=MHATokenToKVPool) is MHATokenToKVPool
    for name, value in (("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "1"), ("SGLANG_CHECK_KV_PAGE_INVARIANTS", "1")):
        monkeypatch.setenv(name, value)
        with pytest.raises(AssertionError, match="must be off"):
            plugin.install()
        monkeypatch.delenv(name)


def test_server_args_force_what_the_plugin_needs():
    kw = plugin.server_args("/m", gate_only=True, mem_fraction_static=0.8, max_running_requests=8)
    assert kw["attention_backend"] == plugin.BACKEND and kw["mem_fraction_static"] == 0.8
    assert all(kw[k] for k in ("disable_radix_cache", "disable_overlap_schedule", "disable_cuda_graph",
                               "disable_prefill_cuda_graph", "disable_decode_cuda_graph", "disable_flashinfer_autotune"))
    assert not kw["enable_mixed_chunk"] and not kw["trust_remote_code"] and kw["page_size"] == 1
    assert not kw["enable_priority_scheduling"] and kw["speculative_algorithm"] is None and kw["max_running_requests"] == 8
    assert json.loads(kw["json_model_override_args"]) == {"architectures": [plugin.ARCH], **plugin.GATE_ONLY}
    with pytest.raises(AssertionError, match="disable_radix_cache"):
        plugin.server_args("/m", disable_radix_cache=False, max_running_requests=8)
    with pytest.raises(AssertionError, match="enable_priority_scheduling"):
        plugin.server_args("/m", enable_priority_scheduling=True, max_running_requests=8)
    from sglang.srt.server_args import ServerArgs

    ServerArgs(**kw)  # every forced keyword is one of SGLang's
    on = plugin.server_args("/m", graphs=True, overlap=True, max_running_requests=8)
    assert not on["disable_cuda_graph"] and not on["disable_decode_cuda_graph"] and not on["disable_overlap_schedule"]
    assert on["disable_prefill_cuda_graph"] and on["disable_radix_cache"]


def test_watchdog_dumps_every_threads_stack(monkeypatch, capfd):
    import sglang.srt.utils.watchdog as watchdog

    tried = []
    monkeypatch.setattr(watchdog, "pyspy_dump_schedulers", lambda: tried.append(True))
    plugin._dump_stacks_on_watchdog()
    watchdog.pyspy_dump_schedulers()
    err = capfd.readouterr().err
    assert "most recent call first" in err and "test_watchdog_dumps_every_threads_stack" in err and tried == [True]


def served_backend(config, monkeypatch, tokens=4096):
    """The backend on SGLang's ReqToTokenPool (4 request slots) and the plugin's allocator."""
    import sglang_atom.backend as backend
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang_atom.allocator import AtomTokenAllocator

    pool = ReqToTokenPool(size=4, max_context_len=2048, device="cpu", enable_memory_saver=False)
    allocator = AtomTokenAllocator(tokens, torch.float32, "cpu", None)
    runner = SimpleNamespace(model_config=config, pp_group=SimpleNamespace(world_size=1), kv_cache_dtype=torch.float32,
                             dtype=torch.float32, device="cpu", max_total_num_tokens=tokens, req_to_token_pool=pool,
                             token_to_kv_pool_allocator=allocator)
    monkeypatch.setattr(backend, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1))
    return backend.AtomAttnBackend(runner), pool, allocator


@ignore_flex_attention_warnings
@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_backend_serves_sglang_batches_and_frees_slots(tmp_path, arm, monkeypatch):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    config = model_config(tmp_path, arm, monkeypatch)
    served, pool, _ = served_backend(config, monkeypatch)
    rule = Rule.from_config(config.hf_config)
    mem = served.memory
    reference = Memory(rule, num_layers=2, kv_heads=2, head_dim=128, num_pages=mem.pool.num_pages, max_requests=4,
                       max_context_length=config.context_len, dtype=torch.float32, device="cpu",
                       num_slots=mem.pool.num_slots)
    g = torch.Generator().manual_seed(0)
    n = 1300
    q, k, v = torch.randn((n, 512), generator=g), torch.randn((n, 2, 128), generator=g), torch.randn((n, 2, 128), generator=g)
    feature = None if rule.gate_only else torch.randn((2, n, 128), generator=g) / 4
    logit = torch.randn((2, n), generator=g) * 4
    layers = [SimpleNamespace(layer_id=i, scaling=128**-0.5) for i in range(2)]  # a forward runs every layer in order
    prompt = 600  # decode-time key logits meet their first crossing 512 steps on
    extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([3]),
                             req_pool_indices_cpu=torch.tensor([3]), extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[prompt])
    batches = [(extend, slice(0, prompt))]
    for pos in range(prompt, n):
        batches.append((SimpleNamespace(forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([3]),
                                        req_pool_indices_cpu=None, positions=torch.tensor([pos])), slice(pos, pos + 1)))
    for batch, s in batches:
        served.init_forward_metadata(batch)
        reference.begin(SimpleNamespace(**{**vars(batch), "forward_mode": Mode(batch.forward_mode.is_decode())}))
        args = (q[s], k[s], v[s], None if feature is None else feature[:, s], logit[:, s])
        call = reference.decode if batch.forward_mode.is_decode() else reference.extend
        for layer in layers:
            out = served.forward(*args[:3], layer, batch, dms_feature=args[3], dms_key_logit=args[4])
            assert torch.equal(out, call(layer.layer_id, *args, layer.scaling))
    for i in range(2):
        assert torch.equal(mem.positions(3)[i], reference.positions(3)[i])
        assert 0 < int(mem.lengths[i].sum()) < 2 * n
    pool.free_rows([3])  # SGLang's release of the slot
    assert mem.used_pages() == 0 and mem.pool.free_pages() == mem.pool.num_pages and not mem.live
    assert mem.used_slots() == 0 and mem.pool.num_slots > 0
    with pytest.raises(AssertionError, match="key logit"):
        served.init_forward_metadata(extend)
        served.forward(*args[:3], layers[0], extend, dms_feature=args[3])
    pool.clear()
    assert not mem.live


@ignore_flex_attention_warnings
@pytest.mark.parametrize("census", [False, True])
def test_capacity_hooks_answer_from_the_memory(tmp_path, monkeypatch, census):
    """SGLang's allocation, decode check, prefill budget, release and idle check on
    one request's prefill and decode: capacity in dense tokens (S // U), each
    forward charged its worst case before it runs and refused when even a fresh
    read of the pool cannot take it, a continuation parked when the budget is
    spent, the idle check exact; under ATOM_CENSUS the census runs before each
    forward and flags a corrupted pool."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_atom.allocator import AtomPrefillBudget

    path = tmp_path / "census.json"
    if census:
        monkeypatch.setenv("ATOM_CENSUS", str(path))
    config = model_config(tmp_path, "mw", monkeypatch)
    served, pool, allocator = served_backend(config, monkeypatch, tokens=1200)
    mem, unit = served.memory, served.memory.unit
    capacity = mem.pool.num_slots // unit
    assert allocator.size == capacity == pool.schedulable_token_capacity(1200) == allocator.available_size()
    from atom.engine.decode import table_cols

    rows, cols = 5 * unit, table_cols(config.context_len, mem.rule.window, mem.rule.page_size)
    tables = rows * (cols + 2) * 4  # the block tables, row lengths and heads come out of SGLang's budget
    assert mem.pool.num_slots == pool_sizes(1200 * unit * 2 * 128 * 4 - tables, 128, torch.float32, mem.rule, rows)[0]
    assert 1100 < capacity < 1200
    g = torch.Generator().manual_seed(1)
    n, prompt = 700, 600
    q, k, v = torch.randn((n, 512), generator=g), torch.randn((n, 2, 128), generator=g), torch.randn((n, 2, 128), generator=g)
    feature, logit = torch.randn((2, n, 128), generator=g) / 4, torch.randn((2, n), generator=g) * 4
    layer = SimpleNamespace(layer_id=0, scaling=128**-0.5)
    slot = pool.alloc_rows(1)[0]

    pool.alloc_aux_to_lengths(req_pool_indices_cpu=torch.tensor([slot]), target_seq_lens_cpu=torch.tensor([prompt]))
    assert allocator.available_size() == capacity - prompt  # charged before the forward, kept by a read
    extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([slot]),
                             req_pool_indices_cpu=torch.tensor([slot]), extend_prefix_lens_cpu=[0],
                             extend_seq_lens_cpu=[prompt], orig_seq_lens=torch.tensor([prompt]), rids=["a"])
    served.init_forward_metadata(extend)
    served.forward(q[:prompt], k[:prompt], v[:prompt], layer, extend, dms_feature=feature[:, :prompt],
                   dms_key_logit=logit[:, :prompt])
    for pos in range(prompt, n):
        pool.alloc_aux_to_lengths(req_pool_indices_cpu=torch.tensor([slot]), target_seq_lens_cpu=torch.tensor([pos + 1]))
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([slot]),
                                 req_pool_indices_cpu=None, positions=torch.tensor([pos]))
        served.init_forward_metadata(decode)
        served.forward(q[pos:pos + 1], k[pos:pos + 1], v[pos:pos + 1], layer, decode,
                       dms_feature=feature[:, pos:pos + 1], dms_key_logit=logit[:, pos:pos + 1])
    held = int(mem.lengths.sum())
    # each forward charged its growth over what SGLang had allocated: the prompt, then one token per step
    assert [c[1:] for c in mem.ledger.pending] == [(prompt * unit,) * 2] + [(unit, unit)] * (n - prompt)
    assert allocator.check_decode_capacity(num_tokens=1, tree_cache=None) and mem.ledger.exact
    assert mem.ledger.used == held and held < unit * n // 2  # only the first layer ran: half the rows
    left = min(mem.pool.num_slots - held, mem.ledger.entries - held) // unit
    assert allocator.available_size() == left and not allocator.check_decode_capacity(num_tokens=left + 1, tree_cache=None)
    tree = SimpleNamespace(supports_mamba=lambda: False, evictable_size=lambda: 0, supports_prefix_sharing=lambda: False)
    budget = allocator.create_prefill_budget(tree)
    assert isinstance(budget, AtomPrefillBudget) and budget.remaining_total == left - 1  # a decode step per live request
    assert budget.available_chunk_tokens(64) == 64
    budget.reserve(budget.remaining_current - 1, 0)  # the round's admissions spend the budget
    assert budget.remaining_current == 0 and budget.available_chunk_tokens(64) is None  # the continuation parks
    mem.ledger.charge(unit, unit)  # a forward charged and run: the next decision reads the pool
    mem.started = mem.ledger.launched
    assert allocator.create_prefill_budget(tree).remaining_total == left - 1
    with pytest.raises(RuntimeError, match="cannot take"):
        pool.alloc_aux_to_lengths(req_pool_indices_cpu=torch.tensor([slot]), target_seq_lens_cpu=torch.tensor([n + left + 1]))
    pool.free_rows([slot])  # SGLang's release (finish, abort or retraction)
    assert not mem.live and allocator.available_size() == capacity and allocator.verify_byte_accounting() == []
    if census:
        stats = json.loads(path.read_text())
        assert stats["checks"] == 1 + (n - prompt) + 1 and stats["violations"] == [] and stats["guard"] == 1
        assert stats["refusals"] == 1 and stats["frees"] == 1 and stats["peak_dense"] == n
        assert stats["capacity"] == capacity and stats["unit"] == unit and stats["held"] == ["a"] and not stats["partial"]
        assert stats["idle"] == dict(free_slots=mem.pool.num_slots, entries=0, free_pages=mem.pool.num_pages, live=0,
                                     forwards=1 + n - prompt, frees=1, violations=[])
    mem.pool.slots.top -= 1  # a slot leaked
    mem.ledger.freed()
    assert allocator.verify_byte_accounting() != []
    if census:
        with pytest.raises(RuntimeError, match="atom census"):
            served.init_forward_metadata(extend)
    pool.clear()  # SGLang's flush
    allocator.clear()
    assert allocator.verify_byte_accounting() == [] and allocator.available_size() == capacity


def test_admission_by_chunk_keeps_the_answers_owed(tmp_path, monkeypatch):
    """The served config's dms_chunk_admission: off, SGLang's rule (a prompt enters when its whole
    length fits, and its new tokens are clipped to the pool); on, a prompt longer than a chunk
    that the rule refuses enters when its first chunk fits beyond the new tokens left to the
    requests that hold memory, a shorter one as before, and a prompt that cannot go on with no
    other request holding memory fails."""
    tree = SimpleNamespace(supports_mamba=lambda: False, evictable_size=lambda: 0, supports_prefix_sharing=lambda: False)
    config = model_config(tmp_path, "mw", monkeypatch)
    _, _, allocator = served_backend(config, monkeypatch, tokens=1200)
    capacity = allocator.size
    long = dict(extend_input_len=3 * capacity, total_tokens=3 * capacity + 40, max_new_tokens=32, input_tokens=3 * capacity,
                swa_host_hit_length=0)
    short = dict(extend_input_len=48, total_tokens=2 * capacity, max_new_tokens=32, input_tokens=48, swa_host_hit_length=0)
    clip = dict(token_capacity=capacity, sliding_window_size=None, chunk_size=64)
    assert allocator.by_chunk is None  # off
    assert allocator.create_prefill_budget(tree).check_prefill(chunk_limit=64, **long) == (False, None)
    assert allocator.max_new_tokens_for_memory(3 * capacity, 32, **clip) == 0 and allocator.by_chunk is None

    config.hf_config.dms_chunk_admission = True
    _, _, allocator = served_backend(config, monkeypatch, tokens=1200)
    assert allocator.by_chunk is False and allocator.size == capacity  # on, no prompt admitted by chunk yet
    assert allocator.max_new_tokens_for_memory(3 * capacity, 32, **clip) == 32
    budget = allocator.create_prefill_budget(tree)
    assert budget.check_prefill(chunk_limit=64, **short) == (False, None) and allocator.by_chunk is False  # one chunk: as before
    assert budget.check_prefill(chunk_limit=0, **long) == (False, None) and allocator.by_chunk is False  # the pass's chunk spent
    assert budget.check_prefill(chunk_limit=64, **long) == (True, 64) and allocator.by_chunk is True

    def holder(new, done=0, finished=False, slot=0):
        return SimpleNamespace(sampling_params=SimpleNamespace(max_new_tokens=new), output_ids=[0] * done,
                               finished=lambda: finished, kv=SimpleNamespace(req_pool_idx=slot))

    allocator.by_chunk = False
    allocator.holders = [holder(capacity - 100)]  # its answer leaves less than the chunk and the prompt's own answer
    assert allocator.answers() == capacity - 100
    assert allocator.create_prefill_budget(tree).check_prefill(chunk_limit=64, **long) == (False, None) and not allocator.by_chunk
    allocator.holders = [holder(capacity - 100, done=10), holder(capacity, finished=True), holder(capacity, slot=None)]
    assert allocator.answers() == capacity - 110  # the tokens left; a finished or retracted request owes none
    budget = allocator.create_prefill_budget(tree)
    assert budget.check_prefill(chunk_limit=64, **long) == (True, 64) and allocator.by_chunk is True
    assert budget.remaining_current == 110 and budget.available_chunk_tokens(64) == 64  # every chunk keeps the reserve
    allocator.holders = [holder(capacity)]  # the prompt's own answer alone takes the pool
    with pytest.raises(RuntimeError, match="cannot go on"):
        allocator.create_prefill_budget(tree).available_chunk_tokens(64)


@ignore_flex_attention_warnings
def test_graph_hooks_split_host_and_device_work(tmp_path, monkeypatch):
    """SGLang's decode CUDA graphs on the backend: the capture's dummy batch (every
    lane on the padding slot) runs without the census and leaves the memory as it
    was; a replay's host metadata (the census, the padded lanes ignored) and its
    in-graph plan decode the request; the scheduler's work is fenced behind whole
    forwards; the decode buffers cover every batch size SGLang captures."""
    from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from test_engine_decode import _pool_bits

    path = tmp_path / "census.json"
    monkeypatch.setenv("ATOM_CENSUS", str(path))
    config = model_config(tmp_path, "mw", monkeypatch)
    served, pool, _ = served_backend(config, monkeypatch, tokens=1200)
    mem = served.memory
    for mode in (ForwardMode.DECODE, ForwardMode.EXTEND):
        assert served.shared_read_ends(mode) is SharedReadEnds.UNKNOWN  # a whole-forward fence
    served.init_cuda_graph_state(pool.size, pool.size)
    with pytest.raises(AssertionError):
        served.init_cuda_graph_state(pool.size + 2, pool.size + 2)
    assert served.get_cuda_graph_seq_len_fill_value() == 1
    g = torch.Generator().manual_seed(2)
    n, prompt = 104, 100
    q, k, v = torch.randn((n, 512), generator=g), torch.randn((n, 2, 128), generator=g), torch.randn((n, 2, 128), generator=g)
    feature, logit = torch.randn((2, n, 128), generator=g) / 4, torch.randn((2, n), generator=g) * 4
    layer = SimpleNamespace(layer_id=0, scaling=128**-0.5)
    slot = pool.alloc_rows(1)[0]
    pool.alloc_aux_to_lengths(req_pool_indices_cpu=torch.tensor([slot]), target_seq_lens_cpu=torch.tensor([prompt]))
    extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([slot]),
                             req_pool_indices_cpu=torch.tensor([slot]), extend_prefix_lens_cpu=[0],
                             extend_seq_lens_cpu=[prompt], orig_seq_lens=torch.tensor([prompt]), rids=["a"])
    served.init_forward_metadata(extend)
    served.forward(q[:prompt], k[:prompt], v[:prompt], layer, extend, dms_feature=feature[:, :prompt],
                   dms_key_logit=logit[:, :prompt])
    checks = json.loads(path.read_text())["checks"]
    before = _pool_bits(mem.pool, mem.tables, mem.lengths, mem.heads)
    lanes = 4
    dummy = SimpleNamespace(forward_mode=ForwardMode.DECODE, req_pool_indices=torch.zeros(lanes, dtype=torch.long),
                            req_pool_indices_cpu=None, positions=torch.zeros(lanes, dtype=torch.long))
    served.init_forward_metadata_out_graph(dummy, in_capture=True)
    served.init_forward_metadata_in_graph(dummy)
    s = slice(prompt, prompt + lanes)
    out = served.forward(q[s], k[s], v[s], layer, dummy, dms_feature=feature[:, s], dms_key_logit=logit[:, s])
    assert bool(out.isfinite().all()) and json.loads(path.read_text())["checks"] == checks
    after = _pool_bits(mem.pool, mem.tables, mem.lengths, mem.heads)
    assert all(torch.equal(before[name], after[name]) for name in before), "the capture's batch changed the memory"
    held = int(mem.lengths[0].sum())
    for pos in range(prompt, n):  # replays: the request among padded lanes
        pool.alloc_aux_to_lengths(req_pool_indices_cpu=torch.tensor([slot]), target_seq_lens_cpu=torch.tensor([pos + 1]))
        lanes_cpu = torch.tensor([0, slot, 0, 0])
        replay = SimpleNamespace(forward_mode=ForwardMode.DECODE, req_pool_indices=lanes_cpu.clone(),
                                 req_pool_indices_cpu=lanes_cpu if pos % 2 else None, positions=torch.tensor([0, pos, 0, 0]))
        served.init_forward_metadata_out_graph(replay)
        served.init_forward_metadata_in_graph(replay)
        x = [pos, pos, pos, pos]
        out = served.forward(q[x], k[x], v[x], layer, replay, dms_feature=feature[:, x], dms_key_logit=logit[:, x])
        assert bool(out.isfinite().all())
    stats = json.loads(path.read_text())
    assert stats["checks"] == checks + n - prompt and stats["violations"] == []
    assert stats["replays"] == n - prompt and stats["forwards"] == 1 + n - prompt  # the extend ran eager
    assert int(mem.lengths[0].sum()) == held + 2 * (n - prompt)  # nothing evicted yet: one token per KV head and step
    assert int(mem.lengths[0, mem.rows(0)].sum()) == 0
    pool.free_rows([slot])
    assert mem.used_pages() == 0 and mem.used_slots() == 0 and not mem.live
