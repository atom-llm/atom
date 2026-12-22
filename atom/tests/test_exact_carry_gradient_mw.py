# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reverse recompute through the multi-window carry (chunked_training
exact_carry_gradient, arm mw), with epsilon compaction, the key gate and the
memory-reads hinge: the chunked gradient equals the gradient through the
compacted carry kept in the graph, and at epsilon 0 the one-chunk
full-length gradient; the detached carry gives neither."""

import copy
import dataclasses
import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import atom.chunked_training as chunked_module
import atom.training.engine as engine_module
from atom.chunked_training import ChunkedTrainingConfig, compact_carried_state
from atom.training.engine import ChunkedExtendModel, AtomTrainerState, ModifiedTrainer, attach_extend_lora
from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom
from helpers import _FakeAccelerator, _eager, _tiny_gate_config

L = 16
EVERY_ROW = lambda _step: (1.0 - 1e-6, 1e6)  # target reads ~0: the hinge is active
NO_ROW = lambda _step: (0.0, 1.0)  # target reads 1: the hinge is off


@pytest.fixture(autouse=True)
def _eager_attention(monkeypatch):
    _eager(monkeypatch)


def _start(kv_heads=1):
    """A policy whose keep logits / tau are of order one, so the retention
    pair's gradients are alive, and which still drops carried tokens at
    epsilon 0.3."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLMAtom(_tiny_gate_config(
        dms_multi_window_initial_alpha_bias=0.3, num_key_value_heads=kv_heads, num_attention_heads=2 * kv_heads))
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.dms_multi_window_qk_scorer.normal_(0.0, 0.03)
            layer.self_attn.dms_proj_alpha.weight.normal_(0.0, 3e-4)
    return model


BASES = {1: _start(1), 2: _start(2)}


def _parts(chunk_size, epsilon, exact, impl, schedule, accumulation=1, kv_heads=1, **chunked):
    config = ChunkedTrainingConfig(
        chunk_size=chunk_size, arm="mw", bucket_size=chunked.pop("bucket_size", 4), epsilon=epsilon, lora_rank=2,
        lora_alpha=4, noise_impl="hash", multi_window_noise_scheme="shared_per_key", attention_impl=impl,
        loss_on_assistant_only=True, exact_carry_gradient=exact, **chunked,
    )
    model = attach_extend_lora(copy.deepcopy(BASES[kv_heads]), config).train()
    torch.manual_seed(3)
    with torch.no_grad():  # LoRA B away from zero, so every adapted projection carries gradient
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.2)
    state = AtomTrainerState()
    state.trainer = SimpleNamespace(state=SimpleNamespace(global_step=0), args=SimpleNamespace(
        process_index=0, logging_strategy=SimpleNamespace(value="steps"), logging_steps=1, max_steps=1))
    wrapper = ChunkedExtendModel(student_model=model, trainer_state=state, dms_schedule=schedule,
                                 tokenizer=SimpleNamespace(eos_token_id=2), chunked_training_config=config)
    fake = SimpleNamespace(
        chunked_training_config=config, optimizer=SimpleNamespace(), _prepare_inputs=lambda inputs: inputs,
        args=SimpleNamespace(optim="adamw_torch", n_gpu=1, torch_empty_cache_steps=None),
        accelerator=_FakeAccelerator(), compute_loss_context_manager=lambda: nullcontext(),
        current_gradient_accumulation_steps=accumulation, trainer_state=state, state=SimpleNamespace(global_step=0),
    )
    return model, wrapper, fake


def _inputs(valid, first_target):
    ids = torch.randint(3, 32, (1, L), generator=torch.Generator().manual_seed(5))
    attention = torch.zeros(1, L, dtype=torch.bool)
    attention[0, :valid] = True
    distill = torch.zeros(1, L, dtype=torch.bool)
    distill[0, first_target:] = True
    return {"input_ids": ids, "attention_mask": attention, "dms_sample_id": torch.tensor([41]),
            "distill_mask": distill & attention}


def _grads(model):
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _step(chunk_size, epsilon, exact, impl="tiled", schedule=EVERY_ROW, valid=L, first_target=1, **kw):
    model, wrapper, fake = _parts(chunk_size, epsilon, exact, impl, schedule, **kw)
    loss = ModifiedTrainer.training_step(fake, wrapper, _inputs(valid, first_target))
    return _grads(model), float(loss), dict(wrapper.trainer_state.logs), wrapper.trainer_state


def _in_graph(chunk_size, epsilon, impl="tiled", schedule=EVERY_ROW, valid=L, first_target=1, accumulation=1, **kw):
    """The reference: the chunks in order, each carry compacted from its
    candidates WITH their graph (keys and values included), one backward
    through all of them."""
    model, wrapper, _ = _parts(chunk_size, epsilon, False, impl, schedule, **kw)
    inputs = _inputs(valid, first_target)
    ids, attention = inputs["input_ids"], inputs["attention_mask"]
    active = torch.tensor([1.0 if schedule is EVERY_ROW else 0.0])
    total, carried = None, None
    for start in range(0, L, chunk_size):
        output = wrapper(
            input_ids=ids[:, start:start + chunk_size], attention_mask=attention[:, start:start + chunk_size],
            sequence_input_ids=ids, sequence_attention_mask=attention, chunk_start=start, carried_states=carried,
            distill_mask=inputs["distill_mask"], dms_sample_id=inputs["dms_sample_id"],
            memory_reads_hinge_active=active, exact_pass="graph",
        )
        total = output.loss if total is None else total + output.loss
        carried = None if output.candidates is None else [
            compact_carried_state(candidate, int(candidate.keep.sum(dim=2).max())) for candidate in output.candidates
        ]
    (total / accumulation).backward()
    return _grads(model)


def _close(a, b, rtol=1e-4, atol=1e-6):
    return a.keys() == b.keys() and all(torch.allclose(a[n], b[n], rtol=rtol, atol=atol) for n in a)


def _gap(a, b):
    return max(((a[n] - b[n]).abs().max() / b[n].abs().max().clamp(min=1e-12)).item() for n in a)


@pytest.mark.parametrize("impl", ["tiled"])
@pytest.mark.parametrize("schedule", [EVERY_ROW, NO_ROW])
@pytest.mark.parametrize("first_target,valid", [(13, L), (1, L), (8, L), (6, 11)])
def test_full_carry_gives_the_full_length_gradient(impl, schedule, first_target, valid):
    """Epsilon 0 (every valid token carried): the one-chunk gradient, with the
    hinge active or not, supervision on the last tokens, everywhere, from a
    chunk boundary, and a right-padded row."""
    full, full_loss, _, _ = _step(L, 0.0, False, impl, schedule, valid, first_target)
    exact, exact_loss, _, _ = _step(4, 0.0, True, impl, schedule, valid, first_target)
    truncated, _, _, _ = _step(4, 0.0, False, impl, schedule, valid, first_target)
    tolerance = dict(rtol=1e-4, atol=1e-6)
    assert any("dms_proj_alpha" in n for n in exact) and any("qk_scorer" in n for n in exact)
    assert _close(exact, full, **tolerance), _gap(exact, full)
    assert not _close(truncated, full, **tolerance), "the detached carry already gave the exact gradient"
    assert exact_loss == pytest.approx(full_loss, rel=1e-5)


def _counting(monkeypatch):
    dropped_carried = []
    record = engine_module.exact_carry_record

    def counting(candidates, carried, **kwargs):
        records = record(candidates, carried, **kwargs)
        dropped_carried.append(sum(int(r.dropped.sum()) for r in records))
        return records

    monkeypatch.setattr(engine_module, "exact_carry_record", counting)
    return dropped_carried


@pytest.mark.parametrize("impl", ["tiled"])
@pytest.mark.parametrize("epsilon", [0.3, 0.5])
def test_compacted_carry_gives_the_in_graph_gradient(monkeypatch, impl, epsilon):
    """Epsilon compaction: carried tokens leave the carry at later boundaries
    (the store's dropped tokens are exercised) and the gradient is the one
    through the compacted carry kept in the graph."""
    dropped_carried = _counting(monkeypatch)
    exact, _, logs, _ = _step(4, epsilon, True, impl)
    reference = _in_graph(4, epsilon, impl)
    truncated, _, _, _ = _step(4, epsilon, False, impl)
    assert sum(dropped_carried) > 0, "no carried token was dropped: the store is not exercised"
    assert _close(exact, reference), _gap(exact, reference)
    assert not _close(truncated, reference)
    assert 0.0 < logs["dms_ever_carried_frac"] < 0.75 and logs["dms_exact_keep_mismatch"] == 0


def test_two_kv_heads_with_per_layer_capacity(monkeypatch):
    dropped_carried = _counting(monkeypatch)
    kw = dict(kv_heads=2, per_layer_capacity=True, bucket_size=2)
    exact, _, _, _ = _step(4, 0.3, True, **kw)
    assert sum(dropped_carried) > 0
    assert _close(exact, _in_graph(4, 0.3, **kw)), _gap(exact, _in_graph(4, 0.3, **kw))


def test_gradient_accumulation_scales_the_injection():
    exact, _, _, _ = _step(4, 0.3, True, accumulation=4)
    assert _close(exact, _in_graph(4, 0.3, accumulation=4))


@pytest.mark.parametrize("missing", ["all", "keys_values", "transfer", "key_bias", "retention", "retention_prev"])
def test_every_gradient_path_is_needed(monkeypatch, missing):
    reference = _in_graph(4, 0.3)
    if missing == "transfer":
        monkeypatch.setattr(chunked_module, "exact_carry_transfer", lambda *_args: None)
    else:
        injection = engine_module.exact_carry_injection

        def mutated(candidates, own_kv, records, grads):
            if missing == "all":
                term, mismatches = injection(candidates, own_kv, records, grads)
                return term.detach(), mismatches
            zeroed = {"keys_values": ("keys", "values"), "key_bias": ("key_bias",), "retention": ("log_retention",),
                      "retention_prev": ("log_retention_prev",)}[missing]
            grads = [dataclasses.replace(g, **{n: torch.zeros_like(getattr(g, n)) for n in zeroed}) for g in grads]
            return injection(candidates, own_kv, records, grads)

        monkeypatch.setattr(engine_module, "exact_carry_injection", mutated)
    exact, _, _, _ = _step(4, 0.3, True)
    assert _gap(exact, reference) > 1e-2, f"dropping {missing} changed the gradient by {_gap(exact, reference):.1e} only"


def test_every_handle_is_released_once_used(monkeypatch):
    """The sweep's candidates are gone before the reverse pass; a reverse
    chunk's candidates, own keys and values and its boundary record are gone
    before the next (earlier) chunk runs; the reverse candidates hold no copy
    of the carry's keys and values."""
    watched = []
    record, injection, leaves = (engine_module.exact_carry_record, engine_module.exact_carry_injection,
                                 engine_module.exact_carry_leaves)

    def watching_record(candidates, carried):
        watched.extend(weakref.ref(t) for c in candidates for t in (c.keys, c.values, c.log_retention))
        return record(candidates, carried)

    def watching_injection(candidates, own_kv, records, grads):
        assert all(c.keys.stride() == (0, 0, 0, 0) for c in candidates), "the reverse candidates copied the carry"
        watched.extend(weakref.ref(t) for c in candidates for t in (c.log_retention, c.log_retention_prev))
        watched.extend(weakref.ref(t) for kv in own_kv for t in kv)
        watched.extend(weakref.ref(r.dropped_keys) for r in records)
        return injection(candidates, own_kv, records, grads)

    def checking_leaves(records, produced, *args, **kwargs):
        gc.collect()
        alive = sum(ref() is not None for ref in watched)
        assert alive == 0, f"{alive} released handles are still alive"
        return leaves(records, produced, *args, **kwargs)

    monkeypatch.setattr(engine_module, "exact_carry_record", watching_record)
    monkeypatch.setattr(engine_module, "exact_carry_injection", watching_injection)
    monkeypatch.setattr(engine_module, "exact_carry_leaves", checking_leaves)
    _step(4, 0.3, True)
    assert watched


def test_the_next_carry_keeps_only_its_new_slots_accumulators(monkeypatch):
    """Once its kept slots have moved to the entering carry, the next carry's
    key and value accumulators hold only the slots taken from the chunk
    (exact_carry_compact), the rows the injection reads; the step is the
    uncompacted one bit for bit."""
    kw = dict(kv_heads=2, per_layer_capacity=True, bucket_size=2)
    seen, injection = [], engine_module.exact_carry_injection

    def watching(candidates, own_kv, records, grads):
        for record, grad in zip(records, grads):
            if grad.new_slots is not None:
                source = chunked_module.kept_source_slots(record.keep, record.validity.size(2))
                new = record.validity & (source >= record.dropped.size(2))
                seen.append((grad.keys.size(0), int(new.sum()), int(record.validity.sum())))
        return injection(candidates, own_kv, records, grads)

    monkeypatch.setattr(engine_module, "exact_carry_injection", watching)
    compacted, loss, _, _ = _step(4, 0.3, True, **kw)
    monkeypatch.setattr(chunked_module, "exact_carry_compact", lambda *_args: None)
    full, full_loss, _, _ = _step(4, 0.3, True, **kw)
    assert seen and all(rows == new for rows, new, _ in seen) and any(rows < valid for rows, _, valid in seen)
    assert loss == full_loss and compacted.keys() == full.keys()
    assert all(torch.equal(compacted[name], full[name]) for name in full)


def test_every_valid_token_before_the_last_chunk_is_carried_at_epsilon_zero():
    _, _, logs, state = _step(4, 0.0, True)
    assert logs["dms_ever_carried_frac"] == pytest.approx(12 / 16)
    assert state._ever_carried_max == pytest.approx(12 / 16)


def test_the_logged_reads_and_boundary_statistics_are_the_sweep_and_prepass_values():
    _, _, logs, _ = _step(4, 0.3, True)
    assert logs["dms_memory_reads_loss"] == pytest.approx(logs["dms_memory_reads_prepass"])
    assert 0.0 < logs["dms_boundary_candidate_closed_frac"] < 1.0


def test_the_mw_exact_gradient_refuses_the_scorer_accumulators_and_dropout():
    ChunkedTrainingConfig(chunk_size=4, arm="mw", exact_carry_gradient=True)
    with pytest.raises(AssertionError, match="carried_scorer_grad"):
        ChunkedTrainingConfig(chunk_size=4, arm="mw", exact_carry_gradient=True, carried_scorer_grad=True)
    with pytest.raises(AssertionError, match="lora_dropout"):
        ChunkedTrainingConfig(chunk_size=4, arm="mw", exact_carry_gradient=True, lora_dropout=0.1)


def test_the_exact_carry_keeps_72_compiled_graphs_and_fails_past_them():
    """Past its limit dynamo runs eagerly the calls whose guards match no graph it kept, so the sweep and the
    reverse pass could round apart: the exact carry's model keeps 72 graphs of each compiled function, and a
    call that would compile past them fails."""
    torch._dynamo.config.fail_on_recompile_limit_hit = False
    _parts(4, 0.0, False, "tiled", EVERY_ROW)
    assert not torch._dynamo.config.fail_on_recompile_limit_hit
    _parts(4, 0.0, True, "tiled", EVERY_ROW)
    assert torch._dynamo.config.recompile_limit >= 72 and torch._dynamo.config.accumulated_recompile_limit >= 72
    assert torch._dynamo.config.fail_on_recompile_limit_hit


@pytest.mark.parametrize("one_shot", [False, True])
def test_the_record_store_reads_back_every_record_bit_for_bit(monkeypatch, one_shot):
    """ExactCarryRecords holds a record's per-slot values once (the valid
    slots, without what the next carry holds) and every read gives the record
    that was set, so the gradient is the same; a one-shot student's retention
    is decided once, so a kept token's values are not stored again."""
    if one_shot:
        torch.manual_seed(0)
        model = Qwen3ForCausalLMAtom(_tiny_gate_config(
            dms_multi_window_gate_only=True, dms_multi_window_scorer=None, dms_multi_window_initial_alpha_bias=0.3))
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.dms_proj_alpha.weight.normal_(0.0, 0.3)
        monkeypatch.setitem(BASES, 1, model)
    reference = _step(4, 0.3, True)[0]
    counts = {"reads": 0, "stored": 0, "kept": 0}

    class Checked(chunked_module.ExactCarryRecords):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.given = {}

        def __setitem__(self, boundary, records):
            self.given[boundary] = records
            super().__setitem__(boundary, records)

        def __getitem__(self, boundary):
            stored = self.stored[boundary] or [None] * len(self.given[boundary])  # None: not stored yet
            records = super().__getitem__(boundary)
            for kept, read, given in zip(stored, records, self.given[boundary]):
                for field in dataclasses.fields(given):
                    a, b = getattr(read, field.name), getattr(given, field.name)
                    assert (a is None) == (b is None), (boundary, field.name)
                    if not isinstance(b, torch.Tensor):  # the host's slot counts
                        assert a == b, (boundary, field.name)
                    elif a is not None:
                        assert a.dtype == b.dtype and torch.equal(a, b), (boundary, field.name)
                        if a.dtype == torch.float32:  # the sign of a zero too
                            assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (boundary, field.name)
                if kept is not None and kept.same is not None:
                    counts["stored"] += kept.log_retention.numel()
                    counts["kept"] += int(read.validity.sum()) - kept.orig_pos.numel()
                counts["reads"] += 1
            return records

    monkeypatch.setattr(engine_module, "ExactCarryRecords", Checked)
    checked = _step(4, 0.3, True)[0]
    assert counts["reads"] > 0 and counts["kept"] > 0, counts
    if one_shot:
        assert counts["stored"] < counts["kept"], counts
    assert all(torch.equal(checked[name], reference[name]) for name in reference)
