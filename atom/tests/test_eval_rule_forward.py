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
"""The evaluation-rule forward of the mw extend arm
(chunked_training.eval_rule_forward): the chunked training forward, epsilon
compaction and the key gate included, gives the logits of the inference
cache (full prefill and decode) on a policy that evicts; the noisy soft
attention gives others. The eviction policy keeps a gradient (the soft
attention's zero-valued term), and the exact carry gradient equals the
gradient through the compacted carry kept in the graph."""

import copy

import pytest
import torch

import atom.attention as dms_attention_module
import atom.training.engine as engine_module
import test_exact_carry_gradient_mw as exact_tests
from helpers import _eager
from test_exact_carry_gradient_mw import EVERY_ROW, L, NO_ROW, _gap, _in_graph, _inputs, _parts, _step
from test_prefill_and_generate import fake_flash_attn_with_kvcache

EVAL_RULE = dict(eval_rule_forward=True)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    _eager(monkeypatch)
    monkeypatch.setattr(dms_attention_module, "flash_attn_with_kvcache", fake_flash_attn_with_kvcache)


def _evicting(model):
    """Keep logits of order tau (0.1) around zero: the evaluation rule evicts
    a share of the keys at every age."""
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "dms_multi_window_qk_scorer" in name:
                p.normal_(0.0, 0.3)
            elif "dms_proj_alpha.weight" in name:
                p.normal_(0.0, 0.03)
    return model


def _training_logits(monkeypatch, eval_rule_forward, epsilon=0.3, chunk_size=4):
    """Logits of every position from the chunked training forward (one row,
    every chunk in order, the carry compacted at each boundary)."""
    model, wrapper, _ = _parts(chunk_size, epsilon, False, "tiled", NO_ROW, eval_rule_forward=eval_rule_forward)
    _evicting(model)
    captured = []
    original = engine_module.chunked_causal_lm_loss

    def capture(**kwargs):
        captured.append(kwargs["logits"].detach())
        return original(**kwargs)

    monkeypatch.setattr(engine_module, "chunked_causal_lm_loss", capture)
    inputs = _inputs(L, 1)
    ids, attention = inputs["input_ids"], inputs["attention_mask"]
    carried = None
    with torch.no_grad():
        for start in range(0, L, chunk_size):
            output = wrapper(
                input_ids=ids[:, start:start + chunk_size], attention_mask=attention[:, start:start + chunk_size],
                sequence_input_ids=ids, sequence_attention_mask=attention, chunk_start=start, carried_states=carried,
                distill_mask=inputs["distill_mask"], dms_sample_id=inputs["dms_sample_id"],
                memory_reads_hinge_active=torch.zeros(1),
            )
            carried = output.carried_states
    monkeypatch.setattr(engine_module, "chunked_causal_lm_loss", original)
    return model, ids, torch.cat(captured, dim=1)


def _inference_logits(model, ids, split=4):
    """(full-prefill logits of every position, prefix prefill + decode logits
    of positions split - 1 .., the cache's compression ratio)."""
    model.eval()
    with torch.no_grad():
        full = model(input_ids=ids, past_key_values=model.get_cache(), use_cache=True).logits
        cache = model.get_cache()
        steps = [model(input_ids=ids[:, :split], past_key_values=cache, use_cache=True).logits[:, -1]]
        for t in range(split, ids.size(1) - 1):
            steps.append(model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits[:, -1])
    model.train()
    return full, torch.stack(steps, dim=1), cache.get_cr()


def test_the_evaluation_rule_forward_gives_the_inference_cache_logits(monkeypatch):
    model, ids, trained = _training_logits(monkeypatch, eval_rule_forward=True)
    full, decoded, cr = _inference_logits(model, ids)
    assert cr > 1.3, f"the policy must evict for the comparison to mean anything (CR {cr})"
    torch.testing.assert_close(trained, full, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(trained[:, 3:-1], decoded, atol=2e-5, rtol=1e-4)
    # the noisy soft attention (every run before eval_rule_forward) is another distribution
    _, _, soft = _training_logits(monkeypatch, eval_rule_forward=False)
    assert (soft - full).abs().max() > 1e-2


@pytest.mark.parametrize("arm", ["mw", "sw"])
@pytest.mark.parametrize("chunk_size", [8, 16])
def test_at_epsilon_one_half_the_carry_is_the_inference_memory(arm, chunk_size):
    """At every boundary the compacted carry holds exactly the keys the inference cache holds
    for the next query (prefill to the boundary, then that query's decode step), per layer and
    KV head, key for key; the policy evicts, and the noisy retention alone would keep others."""
    import test_gate_only as go

    if arm == "mw":
        model, wrapper, _ = _parts(chunk_size, 0.5, False, "tiled", NO_ROW, eval_rule_forward=True)
        _evicting(model)
    else:
        model, wrapper, _ = go._wrapper(go.GRADIENT_BASE, go._chunked_config(chunk_size, 0.5), NO_ROW)
    n = 64
    ids = torch.randint(3, 32, (1, n), generator=torch.Generator().manual_seed(5))
    attention = torch.ones(1, n, dtype=torch.bool)
    inputs = {"distill_mask": attention.clone(), "dms_sample_id": torch.tensor([41])}
    carries, carried = {}, None
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            output = wrapper(
                input_ids=ids[:, start:start + chunk_size], attention_mask=attention[:, start:start + chunk_size],
                sequence_input_ids=ids, sequence_attention_mask=attention, chunk_start=start, carried_states=carried,
                distill_mask=inputs["distill_mask"], dms_sample_id=inputs["dms_sample_id"],
                memory_reads_hinge_active=torch.zeros(1),
            )
            carried = output.carried_states
            if carried is not None:
                carries[start + chunk_size] = [
                    [set(pos[valid].tolist()) for pos, valid in zip(state.orig_pos.flatten(0, 1), state.validity.flatten(0, 1))]
                    for state in carried
                ]
    model.eval()
    dropped = 0
    for end, layers in carries.items():
        cache = model.get_cache(max_context_length=n + 1)
        with torch.no_grad():
            model(input_ids=ids[:, :end], past_key_values=cache, use_cache=True)
            model(input_ids=ids[:, end:end + 1], past_key_values=cache, use_cache=True)
        for layer, pages in enumerate(layers):
            memory = cache.layers[layer]
            for page, kept in enumerate(pages):
                held = set(memory.orig_pos[page, : int(memory.cache_seq_lengths[page])].tolist()) - {end}
                assert kept == held, (end, layer, page, sorted(kept ^ held))
                dropped += end - len(kept)
    model.train()
    assert dropped > 0, "the policy must evict for the comparison to mean anything"


def test_the_eviction_policy_keeps_its_gradient_through_the_soft_term(monkeypatch):
    """The hinge off: the soft attention's zero-valued term is the only path
    from the loss to the retention, and it reaches the qk scorer and the key
    gate of every layer."""
    for eval_rule_forward in (True, False):
        grads, _loss, _logs, _state = _step(4, 0.3, False, schedule=NO_ROW, eval_rule_forward=eval_rule_forward)
        policy = {n: g for n, g in grads.items() if n.endswith(("dms_multi_window_qk_scorer", "dms_proj_alpha.weight"))}
        assert len(policy) == 4 and all(g.abs().max() > 0 for g in policy.values()), sorted(policy)


@pytest.mark.parametrize("epsilon", [0.3, 0.5])
@pytest.mark.parametrize("schedule", [EVERY_ROW, NO_ROW])
@pytest.mark.parametrize("evicting", [False, True])
def test_the_exact_carry_gradient_is_the_in_graph_gradient_under_the_evaluation_rule(
    monkeypatch, epsilon, schedule, evicting
):
    """Keep logits of order one (live retention gradients, the evaluation rule
    keeps every key of the row) and the evicting policy (the hard masks evict)."""
    if evicting:
        monkeypatch.setattr(exact_tests, "BASES", {1: _evicting(copy.deepcopy(exact_tests.BASES[1]))})
    exact, _loss, logs, _state = _step(4, epsilon, True, schedule=schedule, **EVAL_RULE)
    reference = _in_graph(4, epsilon, schedule=schedule, **EVAL_RULE)
    # relative to each parameter's largest gradient: the retention maths is fp32 in
    # both passes (float64 model: 2.7e-7; a missing path moves it by order one)
    assert exact.keys() == reference.keys() and _gap(exact, reference) < 1e-4, _gap(exact, reference)
    assert logs["dms_exact_keep_mismatch"] == 0
    detached, _loss, _logs, _state = _step(4, epsilon, False, schedule=schedule, **EVAL_RULE)
    assert _gap(detached, reference) > 0.1


def test_the_flag_is_the_mw_arm():
    from atom.chunked_training import ChunkedTrainingConfig

    with pytest.raises(AssertionError, match="eval_rule_forward"):
        ChunkedTrainingConfig(chunk_size=4, arm="dense", force_dense=True, eval_rule_forward=True)
    ChunkedTrainingConfig(chunk_size=4, arm="mw", **EVAL_RULE)
