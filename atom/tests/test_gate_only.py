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
"""One-shot eviction on the multi-window path (dms_multi_window_gate_only): a key
is decided once, by minus the one-shot gate's close logit, at its first crossing.
Against a real single-window model with the same weights, keys near the margin
included: the evicted sets and the logits of the inference cache (single-shot and
chunked prefill, decode, left-padded rows), the full-length fold (logits, reads and
gradients on the same noise) and the chunked training forward; the chance closure
at the start from the real noise samplers; the exact carry gradient against the
unchunked reference. The one-shot config differs from the memory arm's in its memory
keys, start and run names only."""

import copy
import json
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import atom.attention as attention_module
import atom.training.engine as engine_module
import models.qwen3.modeling_qwen3_atom as qwen3_module
from atom.attention import compute_multi_window_cumulative_log_retention_from_features, gate_only_cumulative_log_retention
from atom.attention_prefill import prefill_in_chunks
from atom.cache_multi_window import LOG_HALF, AtomMultiWindowCacheLayer, gate_only_log_retention
from atom.chunked_training import ChunkedTrainingConfig, HashNoise, compact_carried_state
from atom.core import AtomTrainingStateAux
from atom.training.engine import (
    ChunkedExtendModel,
    AtomTrainerState,
    ModifiedTrainer,
    _EXTEND_FAMILY_ATTR,
    _configure_gradients,
    attach_extend_lora,
    get_gumbel_dist,
    get_dms_noise,
    get_gumbel_dist,
)
from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom
from helpers import _FakeAccelerator, _eager
from helpers import read_cache
from test_prefill_and_generate import fake_flash_attn_with_kvcache
from helpers import tiny_qwen3_dms_config
from utils import ignore_flex_attention_warnings

SCALE, OFFSET, TAU = 100.0, 5.0, 0.1  # the recipe's gate
SIZES = dict(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
             dms_alpha_scale=SCALE, dms_initial_alpha_offset=OFFSET, dms_tau=TAU)
ONE_SHOT = dict(dms_compression_hinge_enabled=False, dms_memory_reads_loss_weight=1.0, dms_memory_reads_hinge=True)
GATE_ONLY = dict(dms_multi_window_enabled=True, dms_multi_window_gate_only=True, dms_multi_window_scorer=None,
                 dms_multi_window_initial_alpha_bias=OFFSET, dms_multi_window_score_scale=10.0,
                 dms_compression_hinge_enabled=False, dms_memory_reads_loss_weight=1.0, dms_memory_reads_hinge=True)
EVAL_RULE = dict(eval_rule_forward=True)


@pytest.fixture(autouse=True)
def _cpu_decode(request, monkeypatch):
    if "gpu" not in request.node.name:
        monkeypatch.setattr(attention_module, "flash_attn_with_kvcache", fake_flash_attn_with_kvcache)


def _left_padded(lengths, width, decode=0, seed=7):
    """(ids, mask, position ids): rows of these lengths left padded to ``width``, then
    ``decode`` columns every row reads."""
    ids = torch.randint(0, 32, (len(lengths), width + decode), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(ids)
    for row, length in enumerate(lengths):
        mask[row, : width - length] = 0
    return ids, mask, (mask.cumsum(-1) - 1).clamp(min=0)


def _near_margin(model, ids, mask, position_ids):
    """Each layer's gate rescaled, in turn, so that the median of a head's positive
    projections closes by a margin of 1e-3, above the fp32 noise between two paths'
    reduction orders: keys close and keep at margins from there up, and a key with
    0 < keep logit < .088 would close at a second crossing at tau .1."""
    for layer in model.model.layers:
        attn = layer.self_attn
        captured = []
        hook = attn.register_forward_pre_hook(
            lambda _m, _a, kwargs: captured.append(kwargs["pre_attn_norm_hidden_states"].detach()), with_kwargs=True
        )
        with torch.no_grad():
            model(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                  past_key_values=model.get_cache(), use_cache=True)
        hook.remove()
        with torch.no_grad():
            normed = attn.dms_proj_alpha_norm(captured[0])[mask.bool()]
            weight = attn.dms_proj_alpha.weight
            for head in range(weight.size(0)):
                projections = normed.float() @ weight[head].float()
                positive = projections[projections > 0]
                weight[head] *= (OFFSET + 1e-3) / (SCALE * positive.median())
    return model


def _twins(ids, mask, position_ids, dtype=torch.float32, **sizes):
    """(a real single-window model, the gate-only model), one state dict."""
    torch.manual_seed(0)
    one_shot = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**{**SIZES, **sizes}, **ONE_SHOT)).eval()
    gated = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**{**SIZES, **sizes}, **GATE_ONLY)).eval()
    _near_margin(one_shot, ids, mask, position_ids)
    gated.load_state_dict(one_shot.state_dict(), strict=True)
    return one_shot.to(dtype), gated.to(dtype)


@pytest.fixture
def _close_logits(monkeypatch):
    """Every forward's close logits per layer (decisions of the real path)."""
    captured = []
    original = qwen3_module.prepare_attention_input

    def capture(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.append(out[5].detach().clone())
        return out

    monkeypatch.setattr(qwen3_module, "prepare_attention_input", capture)
    return captured


def _run_path(model, ids, mask, position_ids, width, chunk=None):
    """Prefill the first ``width`` columns (one shot or in chunks), decode the rest.
    Returns the logits of the last prefill position and of every decode step, the cache."""
    cache = model.get_cache(max_context_length=ids.size(1) + 1)
    with torch.no_grad():
        if chunk is None:
            out = model(input_ids=ids[:, :width], attention_mask=mask[:, :width], position_ids=position_ids[:, :width],
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
        else:
            out = prefill_in_chunks(model, ids[:, :width], mask[:, :width], cache, chunk,
                                    position_ids=position_ids[:, :width])
        logits = [out.logits[:, -1]]
        for t in range(width, ids.size(1)):
            logits.append(model(input_ids=ids[:, t : t + 1], position_ids=position_ids[:, t : t + 1],
                                past_key_values=cache, use_cache=True).logits[:, -1])
    return torch.stack(logits, dim=1), cache


def _evicted_by_close_logits(captured, lengths, width, layers, heads, window):
    """{(layer, row, head): keys closed by the real gate whose first crossing has
    landed}: the one-shot rule, from the single-shot prefill's close logits, and the
    decode steps' for the tokens they produced."""
    evicted = {}
    decode_steps = len(captured) // layers - 1
    for layer in range(layers):
        prefill = captured[layer]
        for row in range(prefill.size(0)):
            pad = width - lengths[row]
            last = lengths[row] + decode_steps - 1
            for head in range(heads):
                logits = prefill[row, head, pad:].tolist() + [
                    captured[layers * (step + 1) + layer][row, head, 0].item() for step in range(decode_steps)
                ]
                evicted[(layer, row, head)] = {
                    k for k, value in enumerate(logits) if value > 0 and k + window <= last
                }
    return evicted


def _retained_sets(cache, batch):
    out = {}
    for layer, cache_layer in enumerate(cache.layers):
        assert isinstance(cache_layer, AtomMultiWindowCacheLayer)
        rows = read_cache(cache_layer)
        heads = len(rows) // batch
        for page, row in enumerate(rows):
            out[(layer, page // heads, page % heads)] = set(row)
    return out


CASES = {
    "one-row": ([31], 31, 8),
    "left-padded": ([31, 18, 9], 31, 8),
    "left-padded-tail": ([27, 23], 27, 8),
    "ragged-chunks": ([29, 13], 32, 4),
}


@ignore_flex_attention_warnings
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("case", [c if c == "ragged-chunks" else pytest.param(c, marks=pytest.mark.slow) for c in sorted(CASES)])
def test_evicted_sets_and_logits_are_the_real_one_shot_paths(_close_logits, dtype, case):
    """Every path of the inference cache: the keys it evicts are the ones the real
    gate closes, the logits are the real single-window model's."""
    lengths, width, chunk = CASES[case]
    decode = 13
    ids, mask, position_ids = _left_padded(lengths, width, decode)
    one_shot, gated = _twins(ids[:, :width], mask[:, :width], position_ids[:, :width], dtype)
    _close_logits.clear()
    real, _ = _run_path(one_shot, ids, mask, position_ids, width)
    logits_of_real = list(_close_logits)
    config = gated.config
    expected = _evicted_by_close_logits(logits_of_real, lengths, width, config.num_hidden_layers,
                                        config.num_key_value_heads, config.dms_window_size)
    all_keys = [lengths[row] + decode for row in range(len(lengths))]
    margins = torch.cat([t.float().abs().flatten() for t in logits_of_real[: config.num_hidden_layers]])
    assert any(expected.values()), "nothing was evicted: the comparison would be vacuous"
    assert (margins < 0.088).any(), "no key lies near the margin"
    real_chunked, _ = _run_path(one_shot, ids, mask, position_ids, width, chunk=chunk)
    assert (real_chunked - real).abs().max() < 1e-6, "the student's rows may take the real path's chunked prefill"
    for chunked in (None, chunk):
        got, cache = _run_path(gated, ids, mask, position_ids, width, chunk=chunked)
        gap = (got - real).abs().max().item()
        print(f"{case} {dtype} chunk {chunked}: max |logit gap| {gap:.2e}, min |close logit| {margins.min().item():.2e}, "
              f"evicted {sum(len(v) for v in expected.values())} keys")
        assert gap < 1e-6, (case, chunked, gap)
        retained = _retained_sets(cache, len(lengths))
        for (layer, row, head), keys in expected.items():
            assert retained[(layer, row, head)] == set(range(all_keys[row])) - keys, (layer, row, head)
        assert all(layer.key_bias is None for layer in cache.layers), "a decided keep logit is not stored"


@ignore_flex_attention_warnings
def test_no_padding_the_compression_ratio_is_the_real_paths():
    ids, mask, position_ids = _left_padded([31], 31, 7)
    one_shot, gated = _twins(ids[:, :31], mask[:, :31], position_ids[:, :31])
    _, real_cache = _run_path(one_shot, ids, mask, position_ids, 31)
    _, cache = _run_path(gated, ids, mask, position_ids, 31)
    assert real_cache.get_cr() > 1.2
    assert cache.get_cr() == pytest.approx(real_cache.get_cr(), rel=1e-6)


def test_a_tie_keeps_the_key_strictly_and_later_crossings_add_nothing():
    """A keep logit of exactly zero (a bf16 close logit on the grid's zero): the one-shot
    rule keeps it, and every rule reads it as kept wherever logsigmoid(0) rounds."""
    retention = gate_only_log_retention(torch.zeros(3), TAU)
    assert bool((retention > LOG_HALF).all()) and bool((retention.exp() >= 0.5).all())
    keep_logit = torch.tensor([[[0.05, -0.05, 3.0, -3.0, 0.05, 0.0, -0.05, 2.0, 0.05, 1.0, -1.0, 4.0]]])
    grid = gate_only_cumulative_log_retention(keep_logit, 4, tau=TAU)
    assert grid.size() == (1, 12, 2)
    held = gate_only_log_retention(keep_logit, TAU).reshape(12)
    torch.testing.assert_close(grid[0, :8, 0], held[:8])
    torch.testing.assert_close(grid[0, :4, 1], held[:4])
    assert (grid[0, 8:, 0] == 0).all() and (grid[0, 4:, 1] == 0).all()
    # the key gate at every crossing compounds: the keys with a small margin close at the second one
    features = torch.zeros(1, 1, 12, 2)
    compounding = compute_multi_window_cumulative_log_retention_from_features(
        features, features, 4, 0.0, tau=TAU, key_bias=keep_logit)
    assert bool(compounding[0, 0, 1] < LOG_HALF) and bool(grid[0, 0, 1] > LOG_HALF), "the margin .05 key"


def _train_state(config, ids, noise_seed=11):
    """Real one-shot noise at sample ids and the multi-window noise it means for the same
    keys: minus the draw at every crossing (the retrofit's shared_per_key scheme)."""
    batch, seq_len = ids.size()
    shape = (config.num_hidden_layers, batch, config.num_key_value_heads, seq_len)
    dist = get_gumbel_dist(dtype=torch.float32, device=ids.device)
    torch.manual_seed(noise_seed)
    noise = (dist.sample(shape) - dist.sample(shape)).bfloat16()
    crossings = seq_len // config.dms_window_size - 1
    state = AtomTrainingStateAux(
        dms_teacher_mode=False, target_frac_to_close=0.5, current_step=0, grad_acc_step=0, process_index=0,
        noise=noise, right_padding_size=0, kv_cache_shape=shape,
        multi_window_noise=-noise[..., None].expand(*shape, crossings),
    )
    return state


@ignore_flex_attention_warnings
def test_the_full_length_fold_is_the_real_one_shot_training_path(monkeypatch):
    """Train mode on one noise draw: the soft attention's logits, the hinge's value (the
    evaluation rule's reads) and every gradient are the real single-window model's."""
    _eager(monkeypatch)
    ids = torch.randint(0, 32, (2, 32), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    one_shot, gated = _twins(ids, mask, position_ids)
    outputs = {}
    for name, model in (("one_shot", one_shot.train()), ("gated", gated.train())):
        out = model(input_ids=ids, attention_mask=mask.bool(), dms_state=_train_state(model.config, ids))
        (out.logits.pow(2).mean() + out.dms_loss).backward()
        outputs[name] = (out.logits.detach(), float(out.dms_memory_reads_loss), float(out.dms_loss),
                         {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    (logits_a, reads_a, loss_a, grads_a), (logits_b, reads_b, loss_b, grads_b) = outputs["one_shot"], outputs["gated"]
    torch.testing.assert_close(logits_b, logits_a, rtol=1e-5, atol=1e-5)
    assert reads_b == pytest.approx(reads_a, rel=1e-6) and loss_b == pytest.approx(loss_a, rel=1e-6)
    assert reads_a < 1.0, "the evaluation rule must evict"
    assert grads_a.keys() == grads_b.keys() and any("dms_proj_alpha" in n for n in grads_a)
    for name in grads_a:
        torch.testing.assert_close(grads_b[name], grads_a[name], rtol=1e-3, atol=1e-5, msg=name)


def test_config_requires_the_mode_and_needs_no_scorer():
    with pytest.raises(AssertionError, match="dms_multi_window_gate_only needs"):
        tiny_qwen3_dms_config(dms_multi_window_gate_only=True, **ONE_SHOT)
    with pytest.raises(AssertionError, match="no scorer"):
        tiny_qwen3_dms_config(**{**GATE_ONLY, "dms_multi_window_scorer": "qk"})
    assert tiny_qwen3_dms_config(dms_multi_window_enabled=True).dms_multi_window_gate_only is False
    config = tiny_qwen3_dms_config(**GATE_ONLY)
    assert config.dms_multi_window_key_gate
    model = Qwen3ForCausalLMAtom(config)
    assert not [name for name in model.state_dict() if "multi_window" in name]
    assert {name for name in model.state_dict()} == set(Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**ONE_SHOT)).state_dict())
    _, enabled = _configure_gradients(model)
    assert any("dms_proj_alpha" in name for name in enabled)


def test_from_pretrained_keyword_arguments_resolve_the_mode(tmp_path):
    """from_pretrained sets its keyword arguments after __init__: the model resolves them."""
    Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**ONE_SHOT)).save_pretrained(tmp_path)
    keywords = {k: v for k, v in GATE_ONLY.items() if k != "dms_multi_window_scorer"}
    model = Qwen3ForCausalLMAtom.from_pretrained(tmp_path, **keywords)
    assert model.config.dms_multi_window_key_gate and model.config.dms_multi_window_gate_only
    assert model.config.dms_multi_window_scorer is None
    # a one-shot student's saved config can name a scorer it never built: the mode needs none
    saved = json.loads((tmp_path / "config.json").read_text())
    saved["dms_multi_window_scorer"] = "boundary"
    (tmp_path / "config.json").write_text(json.dumps(saved))
    model = Qwen3ForCausalLMAtom.from_pretrained(tmp_path, **keywords)
    assert model.config.dms_multi_window_scorer is None
    assert not [name for name in model.state_dict() if "multi_window" in name]


# ---------------------------------------------------------------------------
# The chunked training path
# ---------------------------------------------------------------------------


def _chunked_config(chunk_size, epsilon, exact=False, impl="tiled", groups=0, **overrides):
    return ChunkedTrainingConfig(
        chunk_size=chunk_size, arm="mw", bucket_size=4, epsilon=epsilon, lora_rank=2, lora_alpha=4, noise_impl="hash",
        multi_window_noise_scheme="shared_per_key", attention_impl=impl, loss_on_assistant_only=True,
        exact_carry_gradient=exact, shared_prompt_groups=groups, **EVAL_RULE, **overrides,
    )


def _wrapper(base, config, schedule):
    model = attach_extend_lora(copy.deepcopy(base), config).train()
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
        current_gradient_accumulation_steps=1, trainer_state=state, state=SimpleNamespace(global_step=0),
    )
    return model, wrapper, fake


NO_ROW = lambda _step: (0.0, 1.0)  # target reads 1: the hinge is off


def test_the_gate_and_the_adapters_train_and_the_embeddings_and_the_head_stay_frozen():
    config = _chunked_config(4, 0.01, exact=True, train_embeddings=False)
    model = attach_extend_lora(copy.deepcopy(_gradient_start()), config)
    families = {name: getattr(p, _EXTEND_FAMILY_ATTR, None) for name, p in model.named_parameters() if p.requires_grad}
    gate = {name for name, family in families.items() if family == "scorer"}
    assert gate == {name for name in families if "dms_proj_alpha" in name}
    assert {name.rsplit(".", 2)[-2] for name in gate} == {"dms_proj_alpha", "dms_proj_alpha_norm"}
    assert {"lora", "normalization", "scorer"} == set(families.values())
    assert not [name for name in families if "embed_tokens" in name or "lm_head" in name or "multi_window" in name]
    assert all("Norm" in type(model.get_submodule(name.rsplit(".", 1)[0])).__name__
               for name, family in families.items() if family == "normalization")


@ignore_flex_attention_warnings
@pytest.mark.parametrize("impl", ["tiled"])
@pytest.mark.parametrize("chunk_size,epsilon", [(4, 0.3), (4, 0.01), (8, 0.0)])
def test_the_chunked_forward_is_the_real_one_shot_path(monkeypatch, impl, chunk_size, epsilon):
    """The chunked training forward under the evaluation rule: its logits are the
    real single-window model's at every position, with no LoRA contribution, and a
    boundary's evaluation-rule retention closes the keys the real gate closes."""
    _eager(monkeypatch)
    ids = torch.randint(3, 32, (1, 16), generator=torch.Generator().manual_seed(5))
    mask = torch.ones_like(ids)
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    one_shot, gated = _twins(ids, mask, position_ids, dms_window_size=2, dms_paged_attention_block_size=1,
                             max_position_embeddings=32)
    closes = []
    eager_prepare = qwen3_module.prepare_attention_input

    def capture_close(*args, **kwargs):
        out = eager_prepare(*args, **kwargs)
        closes.append(out[5][0].detach() > 0)
        return out

    monkeypatch.setattr(qwen3_module, "prepare_attention_input", capture_close)
    with torch.no_grad():
        want = one_shot(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                        past_key_values=one_shot.get_cache(), use_cache=True).logits
    monkeypatch.setattr(qwen3_module, "prepare_attention_input", eager_prepare)
    model, wrapper, _ = _wrapper(gated, _chunked_config(chunk_size, epsilon, impl=impl), NO_ROW)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.zero_()
    captured = []
    original = engine_module.chunked_causal_lm_loss

    def capture(**kwargs):
        captured.append(kwargs["logits"].detach())
        return original(**kwargs)

    monkeypatch.setattr(engine_module, "chunked_causal_lm_loss", capture)
    carried, seen = None, {}
    with torch.no_grad():
        for start in range(0, 16, chunk_size):
            output = wrapper(
                input_ids=ids[:, start : start + chunk_size], attention_mask=mask.bool()[:, start : start + chunk_size],
                sequence_input_ids=ids, sequence_attention_mask=mask.bool(), chunk_start=start, carried_states=carried,
                distill_mask=mask.bool(), dms_sample_id=torch.tensor([41]), memory_reads_hinge_active=torch.zeros(1),
            )
            carried = output.carried_states
            if carried is not None:
                for layer, state in enumerate(carried):
                    assert state.key_bias is None, "a decided keep logit is not carried"
                    for head in range(state.validity.size(1)):
                        valid = state.validity[0, head]
                        positions = state.orig_pos[0, head][valid].tolist()
                        retention = state.eval_log_retention[0, head][valid].tolist()
                        seen.update({(layer, head, p): r for p, r in zip(positions, retention)})
    got = torch.cat(captured, dim=1)
    gap = (got - want).abs().max().item()
    print(f"chunked {impl} chunk {chunk_size} epsilon {epsilon}: max |logit gap| {gap:.2e}")
    assert gap < 1e-5, gap
    closed = 0
    for (layer, head, position), retention in seen.items():
        assert (retention < LOG_HALF) == bool(closes[layer][head, position]), (layer, head, position, retention)
        closed += retention < LOG_HALF
    assert closed > 0, "no carried key is closed: the check would be vacuous"


@ignore_flex_attention_warnings
def test_a_key_holds_one_decision_through_the_chunks_and_nothing_scores(monkeypatch):
    """The real chunked forward over four chunks: a chunk key's noisy retention reads its one
    draw, crossing 0's, and no carried key draws; every column of the grids holds the decision
    and the next chunks read it unchanged, noisy and under the evaluation rule. No scorer
    feature and no scored retention function runs."""
    _eager(monkeypatch)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a gate-only path computed a scorer term")

    for module, name, stub in ((qwen3_module, "compute_multi_window_scorer_features", refuse),
                               (attention_module, "compute_multi_window_scorer_features", refuse),
                               (qwen3_module, "compute_inchunk_log_retention", refuse),
                               (qwen3_module, "compute_carried_log_retention_grid", refuse),
                               (qwen3_module, "COMPILED_RETENTION", (refuse, refuse))):
        monkeypatch.setattr(module, name, stub)
    ids = torch.randint(3, 32, (1, 32), generator=torch.Generator().manual_seed(5))
    mask = torch.ones_like(ids)
    _, gated = _twins(ids, mask, (mask.cumsum(-1) - 1).clamp(min=0), dms_window_size=2,
                      dms_paged_attention_block_size=1, max_position_embeddings=64)
    _, wrapper, _ = _wrapper(gated, _chunked_config(8, 0.0), NO_ROW)
    drawn, calls = [], []
    original_draws, original_retention, original_attention = (
        HashNoise.draws, qwen3_module.gate_only_log_retention, qwen3_module.chunked_dms_attention)

    def spy_draws(self, layer_idx, chunk_start, chunk_len, window_size, orig_pos):
        assert orig_pos is None and window_size == chunk_len, "a carried key draws no noise"
        out = original_draws(self, layer_idx, chunk_start, chunk_len, window_size, orig_pos)
        drawn.append(out[0][..., 0])
        return out

    def spy_retention(keep_logit, tau, noise=None):
        if noise is not None:
            assert noise is drawn[-1] or torch.equal(noise, drawn[-1]), "the noisy retention reads crossing 0's draw"
        return original_retention(keep_logit, tau, noise)

    def spy_attention(**kwargs):
        calls.append(kwargs)
        return original_attention(**kwargs)

    monkeypatch.setattr(HashNoise, "draws", spy_draws)
    monkeypatch.setattr(qwen3_module, "gate_only_log_retention", spy_retention)
    monkeypatch.setattr(qwen3_module, "chunked_dms_attention", spy_attention)
    carried = None
    for start in range(0, 32, 8):
        carried = wrapper(input_ids=ids[:, start : start + 8], attention_mask=mask.bool()[:, start : start + 8],
                          sequence_input_ids=ids, sequence_attention_mask=mask.bool(), chunk_start=start, carried_states=carried,
                          distill_mask=mask.bool(), dms_sample_id=torch.tensor([41]),
                          memory_reads_hinge_active=torch.zeros(1)).carried_states
    layers = gated.config.num_hidden_layers
    assert len(calls) == len(drawn) == 4 * layers
    soft_of, eval_of = {}, {}
    for index, call in enumerate(calls):
        layer = index % layers
        soft = call["soft_inchunk_log_retention"].detach()
        assert bool((soft == soft[:, :, :1]).all()), "a later crossing changed a chunk key's noisy retention"
        hard = call["inchunk_log_retention"]
        assert bool((hard == hard[:, :, :1]).all()), "a later crossing changed a chunk key's evaluation rule"
        for page, local in torch.cartesian_prod(torch.arange(soft.size(0)), torch.arange(soft.size(1))).tolist():
            soft_of[(layer, page, call["chunk_start"] + local)] = float(soft[page, local, 0])
        state = call["carried"]
        if state is None:
            continue
        grid = call["soft_carried_grid"].detach()
        pages = grid.size(0)
        assert bool((grid == grid[:, :, :1]).all()), "a later crossing changed a carried key's noisy retention"
        hard_grid = call["carried_grid"]
        assert bool((hard_grid == hard_grid[:, :, :1]).all()), "a later crossing changed a carried key's evaluation rule"
        for page, slot in state.validity.reshape(pages, -1).nonzero().tolist():
            position = int(state.orig_pos.reshape(pages, -1)[page, slot])
            assert float(grid[page, slot, 0]) == soft_of[(layer, page, position)], (layer, page, position)
            retention = float(state.eval_log_retention.reshape(pages, -1)[page, slot])
            assert eval_of.setdefault((layer, page, position), retention) == retention, (layer, page, position)
    assert eval_of and any(value < LOG_HALF for value in eval_of.values()), "no closed key: the check would be vacuous"


@pytest.mark.parametrize("position_bins", [8])
def test_chance_closure_at_the_start_matches_the_one_shot_rule_by_key_position(position_bins):
    """The real noise samplers at a 128k key range and the start's margin 5: at every key
    position the arm's chance closure (keep logit + its one draw < 0, through the real
    retention) is the one-shot rule's (close logit + its draw > 0), each from its own
    sampler; on one draw the two rules close the same keys."""
    rows, kv_heads, window, length = 16, 8, 512, 131072
    keep_logit = torch.full((rows, kv_heads, length), OFFSET)
    seeds = torch.arange(rows, dtype=torch.int64) * 7919 + 13
    hash_noise = HashNoise(seeds, kv_heads, length // window - 1, shared_per_key=True)
    draws = torch.cat([hash_noise.draws(0, start, 8192, 8192, None)[0][..., 0] for start in range(0, length, 8192)], dim=2)
    arm_closed = gate_only_log_retention(keep_logit, TAU, draws) < LOG_HALF

    state = AtomTrainingStateAux(
        dms_teacher_mode=False, target_frac_to_close=0.5, current_step=0, grad_acc_step=0, process_index=0, noise=None,
        right_padding_size=0, kv_cache_shape=(1, rows, kv_heads, length),
    )
    one_shot_noise = get_dms_noise(
        dist=get_gumbel_dist(torch.bfloat16, torch.device("cpu")), device=torch.device("cpu"), dms_state=state)[0]
    one_shot_closed = -keep_logit + one_shot_noise.float() > 0

    arm_rate, shot_rate = arm_closed.float().mean().item(), one_shot_closed.float().mean().item()
    keys = arm_closed.numel() / position_bins
    binomial = 5 * math.sqrt(shot_rate * (1 - shot_rate) / keys)
    print(f"chance closure at margin {OFFSET}: arm {arm_rate:.5f}, one-shot rule {shot_rate:.5f}")
    for arm, shot in zip(arm_closed.chunk(position_bins, dim=2), one_shot_closed.chunk(position_bins, dim=2)):
        arm_bin, shot_bin = arm.float().mean().item(), shot.float().mean().item()
        print(f"  bin: arm {arm_bin:.5f} one-shot {shot_bin:.5f}")
        assert abs(arm_bin - shot_bin) < 2 * binomial, (arm_bin, shot_bin, binomial)
    # the same draw, sign flipped: the same keys
    same_draw_closed = -keep_logit + (-draws).float() > 0
    assert torch.equal(same_draw_closed, arm_closed)


# ---------------------------------------------------------------------------
# The exact carry gradient and the group step
# ---------------------------------------------------------------------------


def _cos_ratio(grads, reference):
    a = torch.cat([grads[n].flatten().double() for n in sorted(reference)])
    b = torch.cat([reference[n].flatten().double() for n in sorted(reference)])
    return (a @ b / (a.norm() * b.norm())).item(), (a.norm() / b.norm()).item()


def _family(grads, key):
    return {n: g for n, g in grads.items() if key in n}


def _gradient_start():
    """Keep logits of order tau: the retention's gradient is alive and the epsilon
    rule drops carried tokens."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(
        **{**SIZES, "dms_alpha_scale": 1.0, "dms_initial_alpha_offset": 0.3, "num_attention_heads": 2,
           "num_key_value_heads": 1, "max_position_embeddings": 32},
        **GATE_ONLY, dms_window_size=2, dms_paged_attention_block_size=1))
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.dms_proj_alpha.weight.normal_(0.0, 0.3)
    return model


GRADIENT_BASE = _gradient_start()
L, G = 16, 3


def _group(prompt, valid, advantages=(0.8, -0.5, 0.3), length=L):
    ids = torch.randint(3, 32, (G, length), generator=torch.Generator().manual_seed(5))
    ids[1:, :prompt] = ids[0, :prompt]
    attention = torch.zeros(G, length, dtype=torch.bool)
    for r, v in enumerate(valid):
        attention[r, :v] = True
    distill = torch.zeros(G, length, dtype=torch.bool)
    distill[:, prompt:] = True
    distill &= attention
    return {
        "input_ids": ids, "attention_mask": attention, "distill_mask": distill,
        "dms_sample_id": torch.arange(G) + 4 * G, "dms_ce_normalizer": torch.full((G,), 3.0),
        "dms_pg_old_logp": torch.full((G, length), -3.4) * distill,
        "dms_pg_advantage": torch.tensor(advantages)[:, None] * distill, "dms_pg_has": distill.clone(),
    }


def _trainer_step(batch, target_reads, chunk_size, epsilon, groups=G, exact=True, impl="tiled", base=None, **overrides):
    config = _chunked_config(chunk_size, epsilon, exact=exact, impl=impl, groups=groups, policy_gradient_clip=(0.2, 0.28),
                             **overrides)
    schedule = lambda _step: (1.0 - target_reads, 1.0 / target_reads)
    model, wrapper, fake = _wrapper(GRADIENT_BASE if base is None else base, config, schedule)
    ModifiedTrainer.training_step(fake, wrapper, {k: v.clone() for k, v in batch.items()})
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return grads, dict(wrapper.trainer_state.logs)


def _row(batch, r):
    return {k: v[r : r + 1].clone() for k, v in batch.items()}


@ignore_flex_attention_warnings
@pytest.mark.parametrize("prompt,valid", [(9, (16, 13, 11)), (6, (16, 16, 14)), (3, (16, 9, 4))])
def test_the_group_step_is_the_unchunked_gradient_at_full_carry(monkeypatch, prompt, valid):
    """Epsilon 0: the group step of chunked rows against the mean of the rows' one-chunk
    (unchunked) gradients, with the hinge on for some rows and off for others."""
    _eager(monkeypatch)
    batch = _group(prompt, valid)
    reads = [_trainer_step(_row(batch, r), 1.0, L, 0.0)[1]["dms_memory_reads_prepass"] for r in range(G)]
    assert max(reads) - min(reads) > 1e-3 and max(reads) < 1.0, reads
    target = (min(reads) + max(reads)) / 2
    singles = [_trainer_step(_row(batch, r), target, L, 0.0)[0] for r in range(G)]
    reference = {k: sum(g[k] for g in singles) / G for k in singles[0]}
    grouped, logs = _trainer_step(batch, target, 4, 0.0)
    assert logs["dms_exact_keep_mismatch"] == 0 and logs["dms_exact_kv_mismatch"] == 0
    assert grouped.keys() == reference.keys() and not any("multi_window" in n for n in grouped)
    cos, ratio = _cos_ratio(grouped, reference)
    gate_cos, gate_ratio = _cos_ratio(_family(grouped, "dms_proj_alpha"), _family(reference, "dms_proj_alpha"))
    print(f"group vs unchunked, prompt {prompt} valid {valid}: cos {cos:.7f} ratio {ratio:.6f}; "
          f"gate cos {gate_cos:.7f} ratio {gate_ratio:.6f}")
    assert 1 - cos < 1e-6 and abs(ratio - 1) < 1e-4
    assert 1 - gate_cos < 1e-6 and abs(gate_ratio - 1) < 1e-4
    assert any(g.abs().max() > 0 for g in _family(reference, "dms_proj_alpha").values()), "the gate must train"


def _in_graph(batch, chunk_size, epsilon, target_reads):
    """The reference under compaction: the chunks in order, each carry compacted from its
    candidates with their graph, one backward through all of them (one row)."""
    schedule = lambda _step: (1.0 - target_reads, 1.0 / target_reads)
    model, wrapper, _ = _wrapper(GRADIENT_BASE, _chunked_config(chunk_size, epsilon, policy_gradient_clip=(0.2, 0.28), groups=G), schedule)
    ids, attention = batch["input_ids"], batch["attention_mask"]
    active = torch.tensor([1.0])
    total, carried = None, None
    for start in range(0, L, chunk_size):
        output = wrapper(
            input_ids=ids[:, start : start + chunk_size], attention_mask=attention[:, start : start + chunk_size],
            sequence_input_ids=ids, sequence_attention_mask=attention, chunk_start=start, carried_states=carried,
            distill_mask=batch["distill_mask"], dms_sample_id=batch["dms_sample_id"], ce_normalizer=batch["dms_ce_normalizer"],
            pg_old_logp=batch["dms_pg_old_logp"], pg_advantage=batch["dms_pg_advantage"], pg_has=batch["dms_pg_has"],
            memory_reads_hinge_active=active, exact_pass="graph",
        )
        total = output.loss if total is None else total + output.loss
        carried = None if output.candidates is None else [
            compact_carried_state(candidate, int(candidate.keep.sum(dim=2).max())) for candidate in output.candidates
        ]
    total.backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@ignore_flex_attention_warnings
@pytest.mark.parametrize("epsilon", [0.01, 0.3])
def test_the_exact_carry_is_the_in_graph_gradient_under_compaction(monkeypatch, epsilon):
    _eager(monkeypatch)
    row = _row(_group(1, (16, 16, 16), advantages=(0.8, 0.0, 0.0)), 0)
    exact, logs = _trainer_step(row, 1e-6, 4, epsilon)
    reference = _in_graph(row, 4, epsilon, 1e-6)
    truncated, _ = _trainer_step(row, 1e-6, 4, epsilon, exact=False)
    assert logs["dms_exact_keep_mismatch"] == 0
    cos, ratio = _cos_ratio(exact, reference)
    gate_cos, gate_ratio = _cos_ratio(_family(exact, "dms_proj_alpha"), _family(reference, "dms_proj_alpha"))
    truncated_cos, _ = _cos_ratio(truncated, reference)
    print(f"exact vs in-graph, epsilon {epsilon}: cos {cos:.7f} ratio {ratio:.6f}; gate cos {gate_cos:.7f} "
          f"ratio {gate_ratio:.6f}; detached carry cos {truncated_cos:.5f}")
    assert 1 - cos < 1e-6 and abs(ratio - 1) < 1e-4 and 1 - gate_cos < 1e-6 and abs(gate_ratio - 1) < 1e-4
    assert 1 - truncated_cos > 1e-3, "the detached carry already gave the exact gradient: the check cannot fail"


@ignore_flex_attention_warnings
def test_carry_snapshots_give_the_one_shot_arm_the_same_gradient(monkeypatch):
    """carry_snapshot_chunks on the one-shot arm's group step (seven shared chunks, epsilon dropping carried
    tokens, the hinge on): the gradients and the logged values of the step that holds every boundary's record,
    bit for bit."""
    _eager(monkeypatch)
    batch = _group(27, (32, 31, 29), length=32)
    held, held_logs = _trainer_step(batch, 1e-6, 4, 0.3)
    assert 0 < held_logs["dms_ever_carried_frac"] < 1 and any(g.abs().max() > 0 for g in _family(held, "dms_proj_alpha").values())
    for every in (2, 3):
        grads, logs = _trainer_step(batch, 1e-6, 4, 0.3, carry_snapshot_chunks=every)
        assert grads.keys() == held.keys() and all(torch.equal(grads[name], held[name]) for name in held)
        assert logs == held_logs and logs["dms_exact_keep_mismatch"] == 0 and logs["dms_exact_kv_mismatch"] == 0


# ---------------------------------------------------------------------------
# The config and the GPU kernels
# ---------------------------------------------------------------------------

NEEDS_GPU = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]


@ignore_flex_attention_warnings
@pytest.mark.parametrize("device,window,block,lengths,chunk,decode", [
    pytest.param("cpu", 64, 32, [180], 128, 80, id="cpu-row", marks=pytest.mark.slow),
    pytest.param("cpu", 64, 32, [180, 90], 128, 80, id="cpu-padded", marks=pytest.mark.slow),
    # compiled FlexAttention, the compiled decode step and flash_attn_with_kvcache at the real page size
    pytest.param("cuda", 512, 256, [1400], 1024, 600, id="gpu-row", marks=NEEDS_GPU),
    pytest.param("cuda", 512, 256, [1400, 700], 1024, 600, id="gpu-padded", marks=NEEDS_GPU),
])
def test_the_kernels_are_the_real_one_shot_paths(device, window, block, lengths, chunk, decode):
    """The memory arm's kernels in bf16: the gate-only model's logits and compression
    against the real single-window model's. bf16 rounding could leave a gap, so it is
    measured against the eviction's own effect on the logits."""
    width = max(lengths)
    ids, mask, position_ids = (t.to(device) for t in _left_padded(lengths, width, decode))
    config = {**SIZES, "hidden_size": 64, "intermediate_size": 128, "head_dim": 32, "dms_window_size": window,
              "dms_paged_attention_block_size": block, "max_position_embeddings": 4096}
    torch.manual_seed(0)
    one_shot = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**config, **ONE_SHOT)).eval().to(device).bfloat16()
    gated = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**config, **GATE_ONLY)).eval().to(device).bfloat16()
    dense = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**config, **ONE_SHOT, dms_disable_eviction=True)).eval().to(device).bfloat16()
    _near_margin(one_shot, ids[:, :width], mask[:, :width], position_ids[:, :width])
    gated.load_state_dict(one_shot.state_dict(), strict=True)
    dense.load_state_dict(one_shot.state_dict(), strict=True)
    real, real_cache = _run_path(one_shot, ids, mask, position_ids, width)
    full_memory, _ = _run_path(dense, ids, mask, position_ids, width)
    effect = (full_memory - real).abs().max().item()
    assert real_cache.get_cr() > 1.1 and effect > 0
    for chunked in (None, chunk):
        got, cache = _run_path(gated, ids, mask, position_ids, width, chunk=chunked)
        gap = (got - real).abs().max().item()
        print(f"{device} chunk {chunked}: max |logit gap| {gap:.3e}, eviction's effect {effect:.3e}, "
              f"CR {cache.get_cr():.4f} vs {real_cache.get_cr():.4f}")
        assert gap < 0.1 * effect, (gap, effect)
        if len(lengths) == 1:  # the two caches count a padded row's length differently
            # the kernels' bf16 rounding differs by path, so a later layer's near-margin key may flip
            assert cache.get_cr() == pytest.approx(real_cache.get_cr(), rel=5e-3)


@ignore_flex_attention_warnings
@pytest.mark.parametrize("device", [
    pytest.param("cpu", id="cpu"), pytest.param("cuda", id="gpu", marks=NEEDS_GPU),
])
def test_the_group_step_on_the_kernels_is_the_unchunked_gradient(monkeypatch, device):
    """The tiled kernel (Triton on a GPU) under the group step, full carry, at a geometry
    its blocks accept: the mean of the rows' one-chunk gradients, in fp32."""
    if device == "cpu":
        _eager(monkeypatch)
    torch.manual_seed(0)
    window, chunk, length = 16, 64, 256
    base = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(
        **{**SIZES, "dms_alpha_scale": 1.0, "dms_initial_alpha_offset": 0.3, "hidden_size": 64, "intermediate_size": 128,
           "head_dim": 32, "dms_window_size": window, "dms_paged_attention_block_size": 8, "max_position_embeddings": 512},
        **GATE_ONLY)).to(device)
    with torch.no_grad():
        for layer in base.model.layers:
            layer.self_attn.dms_proj_alpha.weight.normal_(0.0, 0.3)
    batch = {k: v.to(device) for k, v in _group(100, (256, 210, 170), length=length).items()}

    def step(rows, target, chunk_size):
        return _trainer_step(rows, target, chunk_size, 0.0, base=base)

    reads = [step(_row(batch, r), 1.0, length)[1]["dms_memory_reads_prepass"] for r in range(G)]
    assert max(reads) - min(reads) > 1e-3 and max(reads) < 1.0, reads
    target = (min(reads) + max(reads)) / 2
    singles = [step(_row(batch, r), target, length)[0] for r in range(G)]
    reference = {k: sum(g[k] for g in singles) / G for k in singles[0]}
    grouped, logs = step(batch, target, chunk)
    cos, ratio = _cos_ratio(grouped, reference)
    gate_cos, gate_ratio = _cos_ratio(_family(grouped, "dms_proj_alpha"), _family(reference, "dms_proj_alpha"))
    print(f"{device} group vs unchunked: cos {cos:.7f} ratio {ratio:.6f}; gate cos {gate_cos:.7f} ratio {gate_ratio:.6f}")
    assert logs["dms_exact_keep_mismatch"] == 0 and logs["dms_exact_kv_mismatch"] == 0
    assert 1 - cos < 1e-4 and abs(ratio - 1) < 1e-3 and 1 - gate_cos < 1e-4 and abs(gate_ratio - 1) < 1e-3
