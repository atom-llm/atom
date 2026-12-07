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

"""Exact chunked prefill: chunk by chunk against the cache must reproduce the
single-shot prefill — the retained memory (positions, K/V, cumulative
log-retention), the last-position logits, and the decode that follows — for
the multi-window memory and for the dense arm, on both model families."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from atom.attention import (
    NEVER_EVICTED,
    advance_multi_window_carried_state,
    compute_multi_window_inference_state,
)
from atom.attention_prefill import prefill_in_chunks
from atom.cache_multi_window import AtomMultiWindowCacheLayer
from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom
from helpers import read_cache
from helpers import tiny_qwen3_dms_config
from utils import ignore_flex_attention_warnings

WINDOW = 4
TOL = 1e-9
SCORER = dict(score_scale=3.0, initial_alpha_bias=0.0, tau=1.0)


# ---------------------------------------------------------------------------
# Survival maths: chunk-wise state against the single-shot state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("chunk,token_slice", [(4, None), (8, None), (8, 3)])
def test_carried_state_matches_single_shot(seed, chunk, token_slice):
    """Rows of different lengths; the first chunk is ragged, so later chunks
    start at row-local positions that are not multiples of the window."""
    torch.manual_seed(seed)
    rank, lengths = 3, [29, 18, 8]
    seq_len = max(lengths)
    klr = torch.randn(len(lengths), 1, seq_len, rank)
    blr = torch.randn(len(lengths), 1, seq_len, rank)
    death_ref, retention_ref = compute_multi_window_inference_state(
        klr, blr, WINDOW, lengths=torch.tensor(lengths), **SCORER
    )

    for row, length in enumerate(lengths):
        first = length - (length - 1) // chunk * chunk
        death, retention = compute_multi_window_inference_state(
            klr[row : row + 1, :, :first], blr[row : row + 1, :, :first], WINDOW, **SCORER
        )
        alive = death[0] == NEVER_EVICTED
        positions = torch.arange(first)[alive]
        retention = retention[0][alive]
        deaths = {int(p): int(d) for p, d in enumerate(death[0]) if d != NEVER_EVICTED}
        for start in range(first, length, chunk):
            end = start + chunk
            carried_death, carried_retention = advance_multi_window_carried_state(
                key_features=klr[row, :, positions],
                boundary_low_rank=blr[row, :, start:end],
                log_retention=retention[None],
                orig_pos=positions[None],
                start=torch.tensor([start]),
                window_size=WINDOW,
                token_slice=token_slice,
                **SCORER,
            )
            new_death, new_retention = compute_multi_window_inference_state(
                klr[row : row + 1, :, start:end], blr[row : row + 1, :, start:end], WINDOW, **SCORER
            )
            deaths.update(
                {int(p): int(d) for p, d in zip(positions, carried_death[0]) if d != NEVER_EVICTED}
            )
            deaths.update(
                {start + i: start + int(d) for i, d in enumerate(new_death[0]) if d != NEVER_EVICTED}
            )
            keep_carried = carried_death[0] == NEVER_EVICTED
            keep_new = new_death[0] == NEVER_EVICTED
            positions = torch.cat([positions[keep_carried], torch.arange(start, end)[keep_new]])
            retention = torch.cat([carried_retention[0][keep_carried], new_retention[0][keep_new]])

        ref_alive = death_ref[row, :length] == NEVER_EVICTED
        assert positions.tolist() == torch.arange(length)[ref_alive].tolist()
        torch.testing.assert_close(retention, retention_ref[row, :length][ref_alive])
        assert deaths == {
            p: int(d) for p, d in enumerate(death_ref[row, :length]) if d != NEVER_EVICTED
        }
        if row == 0:
            assert deaths, "nothing was evicted: the test would be vacuous"


# ---------------------------------------------------------------------------
# Model level
# ---------------------------------------------------------------------------


def _left_padded(lengths, vocab_size, pad_to=None):
    seq_len = pad_to or max(lengths)
    input_ids = torch.zeros((len(lengths), seq_len), dtype=torch.long)
    attention_mask = torch.zeros((len(lengths), seq_len), dtype=torch.long)
    for row, n in enumerate(lengths):
        input_ids[row, seq_len - n :] = torch.randint(0, vocab_size, (n,))
        attention_mask[row, seq_len - n :] = 1
    return input_ids, attention_mask


def _memory(cache):
    """Per multi-window layer, per page row: {position: (R, key, value, feature)}."""
    return [
        read_cache(layer) for layer in cache.layers if isinstance(layer, AtomMultiWindowCacheLayer)
    ]


def _assert_same_memory(cache_a, cache_b):
    layers_a, layers_b = _memory(cache_a), _memory(cache_b)
    assert len(layers_a) == len(layers_b) > 0
    for rows_a, rows_b in zip(layers_a, layers_b):
        for row_a, row_b in zip(rows_a, rows_b):
            assert sorted(row_a) == sorted(row_b)
            for pos in row_a:
                assert row_a[pos][0] == pytest.approx(row_b[pos][0], rel=1e-6, abs=1e-6)
                for t_a, t_b in zip(row_a[pos][1:], row_b[pos][1:]):
                    torch.testing.assert_close(t_a, t_b, atol=TOL, rtol=TOL)


def _assert_chunked_matches_single_shot(model, lengths, chunk, pad_to=None, decode_steps=6):
    # float64: the two paths differ by reduction order only, and the keep
    # logits amplify float32 noise by the score scale
    model = model.double()
    input_ids, attention_mask = _left_padded(lengths, model.config.vocab_size, pad_to)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        single = model.get_cache()
        out_single = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=single,
            use_cache=True,
            logits_to_keep=1,
        )
        chunked = model.get_cache()
        out_chunked = prefill_in_chunks(
            model, input_ids, attention_mask, chunked, chunk, position_ids=position_ids
        )
        assert out_chunked.logits.shape == out_single.logits.shape
        torch.testing.assert_close(out_chunked.logits, out_single.logits, atol=TOL, rtol=TOL)
        if not model.config.dms_disable_eviction:
            _assert_same_memory(single, chunked)
            assert single.get_cr() > 1.0, "nothing was evicted: the test would be vacuous"
            assert chunked.get_cr() == pytest.approx(single.get_cr())

        # the decode that follows reads the same memory, frozen for graph
        # capture on the chunked side (eager on the other)
        horizon = max(lengths) + decode_steps + 1
        for layer in chunked.layers:
            layer.freeze_for_graph_decode(horizon)
        tokens = out_single.logits[:, -1].argmax(-1, keepdim=True)
        positions = torch.tensor(lengths)[:, None]
        for step in range(decode_steps):
            step_single, step_chunked = (
                model(
                    input_ids=tokens,
                    position_ids=positions + step,
                    past_key_values=cache,
                    use_cache=True,
                ).logits
                for cache in (single, chunked)
            )
            torch.testing.assert_close(step_chunked, step_single, atol=TOL, rtol=TOL)
            tokens = step_single[:, -1].argmax(-1, keepdim=True)
        if not model.config.dms_disable_eviction:
            _assert_same_memory(single, chunked)


MW = dict(
    dms_multi_window_enabled=True,
    dms_multi_window_score_scale=50.0,
    dms_multi_window_initial_alpha_bias=0.0,
)

# (lengths, chunk, pad_to): one row; rows starting in different chunks, off the
# chunk boundaries; a row that starts on a boundary; columns of pure padding;
# a prompt shorter than the chunk; a one-token first chunk
CASES = [
    ([29], 8, None),
    ([29, 18], 8, None),
    ([30, 9, 22], 4, None),
    ([27, 11], 8, 32),
    ([7, 5], 8, None),
    ([25, 13], 12, None),
]


@ignore_flex_attention_warnings
@pytest.mark.parametrize("scorer", ["qk"])
@pytest.mark.parametrize("lengths,chunk,pad_to", CASES)
def test_qwen3_multi_window(scorer, lengths, chunk, pad_to):
    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(
        num_hidden_layers=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        dms_multi_window_scorer=scorer,
        **MW,
    )
    model = Qwen3ForCausalLMAtom(config).eval()
    if scorer == "qk":  # zero-initialised: give it something to decide with
        for layer in model.model.layers:
            torch.nn.init.normal_(layer.self_attn.dms_multi_window_qk_scorer, std=0.5)
    _assert_chunked_matches_single_shot(model, lengths, chunk, pad_to)


def _key_bias_by_position(cache):
    """Per multi-window layer and page row: {position: key-side keep logit}."""
    out = []
    for layer in cache.layers:
        if isinstance(layer, AtomMultiWindowCacheLayer):
            lengths = layer.cache_seq_lengths.tolist()
            out.append([
                dict(zip(layer.orig_pos[r, :n].tolist(), layer.key_bias[r, :n].tolist())) for r, n in enumerate(lengths)
            ])
    return out


@ignore_flex_attention_warnings
@pytest.mark.parametrize("lengths,chunk,pad_to", CASES)
def test_qwen3_multi_window_key_gate(lengths, chunk, pad_to):
    """The key gate's key-side keep logit at every crossing (the chunked extend
    arm's policy): the chunked prefill keeps the single-shot memory, the
    stored key-side logits included, and decodes the same."""
    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(
        num_hidden_layers=2, num_key_value_heads=2, max_position_embeddings=64, dms_multi_window_scorer="qk",
        dms_multi_window_key_gate=True, **MW,
    )
    model = Qwen3ForCausalLMAtom(config).eval()
    for layer in model.model.layers:
        torch.nn.init.normal_(layer.self_attn.dms_multi_window_qk_scorer, std=0.5)
        torch.nn.init.normal_(layer.self_attn.dms_proj_alpha.weight, std=0.3)
    _assert_chunked_matches_single_shot(model, lengths, chunk, pad_to)
    input_ids, attention_mask = _left_padded(lengths, config.vocab_size, pad_to)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        single, chunked = model.get_cache(), model.get_cache()
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=single,
              use_cache=True, logits_to_keep=1)
        prefill_in_chunks(model, input_ids, attention_mask, chunked, chunk, position_ids=position_ids)
    for rows_single, rows_chunked in zip(_key_bias_by_position(single), _key_bias_by_position(chunked)):
        for row_single, row_chunked in zip(rows_single, rows_chunked):
            assert sorted(row_single) == sorted(row_chunked)
            assert [row_single[k] for k in sorted(row_single)] == pytest.approx(
                [row_chunked[k] for k in sorted(row_chunked)], rel=1e-9, abs=1e-9)


@ignore_flex_attention_warnings
@pytest.mark.parametrize("key_gate", [False, True])
@pytest.mark.parametrize("lengths,chunk", [([29, 18], 8), ([30, 9, 22], 4)])
def test_repeated_rows_are_the_prefill_of_the_repeated_prompts(key_gate, lengths, chunk):
    """repeat_rows (one prefill per prompt, its rows copied to the prompt's n
    samples) holds the memory of a prefill of every prompt n times, and the
    copies decode independently: each reads, extends and compacts its own
    pages."""
    n = 3
    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(
        num_hidden_layers=2, num_key_value_heads=2, max_position_embeddings=64, dms_multi_window_scorer="qk",
        dms_multi_window_key_gate=key_gate, **MW,
    )
    model = Qwen3ForCausalLMAtom(config).eval().double()
    for layer in model.model.layers:
        torch.nn.init.normal_(layer.self_attn.dms_multi_window_qk_scorer, std=0.5)
        torch.nn.init.normal_(layer.self_attn.dms_proj_alpha.weight, std=0.3)
    input_ids, attention_mask = _left_padded(lengths, config.vocab_size)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        once, each = model.get_cache(), model.get_cache()
        logits_once = prefill_in_chunks(model, input_ids, attention_mask, once, chunk, position_ids=position_ids).logits
        for layer in once.layers:
            used = int((layer.block_table != -1).sum())
            layer.repeat_rows(n)
            # the copies' pages only: none of the prefill's free pages
            assert layer.key_blocks.size(0) == layer.value_blocks.size(0) == n * used
            assert layer.free_page_ids.numel() == 0
        logits_each = prefill_in_chunks(
            model, input_ids.repeat_interleave(n, 0), attention_mask.repeat_interleave(n, 0), each, chunk,
            position_ids=position_ids.repeat_interleave(n, 0),
        ).logits
        torch.testing.assert_close(logits_once.repeat_interleave(n, 0), logits_each, atol=TOL, rtol=TOL)
        _assert_same_memory(once, each)
        if key_gate:
            assert _key_bias_by_position(once) == _key_bias_by_position(each)
        # distinct tokens per copy over several windows: the copies diverge
        positions = torch.tensor(lengths).repeat_interleave(n)[:, None]
        for step in range(3 * WINDOW + 1):
            tokens = torch.randint(0, config.vocab_size, (len(lengths) * n, 1))
            step_once, step_each = (
                model(input_ids=tokens, position_ids=positions + step, past_key_values=cache, use_cache=True).logits
                for cache in (once, each)
            )
            torch.testing.assert_close(step_once, step_each, atol=TOL, rtol=TOL)
        _assert_same_memory(once, each)
        assert once.get_cr() == pytest.approx(each.get_cr()) and once.get_cr() > 1.0


@ignore_flex_attention_warnings
@pytest.mark.parametrize("policy", ["qk", "qk_key_gate", "gate_only"])
def test_selected_rows_keep_their_memory_and_release_the_rest(policy):
    """select_rows (finished samples leave the batch) keeps every remaining
    row's memory, so its decode is the undropped cache's, and the new pool
    holds the remaining rows' pages only."""
    n, lengths = 3, [29, 18]
    torch.manual_seed(0)
    policy_kwargs = {
        "qk": dict(dms_multi_window_scorer="qk"),
        "qk_key_gate": dict(dms_multi_window_scorer="qk", dms_multi_window_key_gate=True),
        "gate_only": dict(dms_multi_window_scorer=None, dms_multi_window_gate_only=True),
    }[policy]
    config = tiny_qwen3_dms_config(
        num_hidden_layers=2, num_key_value_heads=2, max_position_embeddings=64, **policy_kwargs, **MW,
    )
    model = Qwen3ForCausalLMAtom(config).eval().double()
    for layer in model.model.layers:
        if policy != "gate_only":
            torch.nn.init.normal_(layer.self_attn.dms_multi_window_qk_scorer, std=0.5)
        torch.nn.init.normal_(layer.self_attn.dms_proj_alpha.weight, std=0.3)
    input_ids, attention_mask = _left_padded(lengths, config.vocab_size)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    positions = torch.tensor(lengths).repeat_interleave(n)[:, None]
    keep = torch.tensor([0, 2, 4])  # rows of both prompts, not contiguous
    with torch.no_grad():
        full, dropped = model.get_cache(), model.get_cache()
        for cache in (full, dropped):
            prefill_in_chunks(model, input_ids, attention_mask, cache, 8, position_ids=position_ids)
            for layer in cache.layers:
                layer.repeat_rows(n)
        for step in range(2 * WINDOW + 1):  # the copies diverge across a few windows
            tokens = torch.randint(0, config.vocab_size, (len(lengths) * n, 1))
            for cache in (full, dropped):
                model(input_ids=tokens, position_ids=positions + step, past_key_values=cache, use_cache=True)
        for layer in dropped.layers:
            src = (keep[:, None] * layer.num_heads + torch.arange(layer.num_heads)).reshape(-1)
            used = int((layer.block_table[src] != -1).sum())
            layer.select_rows(keep)
            assert layer.key_blocks.size(0) == layer.value_blocks.size(0) == used
            assert layer.free_page_ids.numel() == 0 and layer.batch_size == keep.numel()
        for step in range(2 * WINDOW + 1, 5 * WINDOW + 2):
            tokens = torch.randint(0, config.vocab_size, (len(lengths) * n, 1))
            logits_full = model(input_ids=tokens, position_ids=positions + step, past_key_values=full, use_cache=True).logits
            logits_dropped = model(input_ids=tokens[keep], position_ids=(positions + step)[keep], past_key_values=dropped,
                                   use_cache=True).logits
            torch.testing.assert_close(logits_dropped, logits_full[keep], atol=TOL, rtol=TOL)
        heads = dropped.layers[0].num_heads
        rows = (keep[:, None] * heads + torch.arange(heads)).reshape(-1).tolist()
        for kept_rows, all_rows in zip(_memory(dropped), _memory(full)):
            assert [sorted(r) for r in kept_rows] == [sorted(all_rows[i]) for i in rows]


@ignore_flex_attention_warnings
@pytest.mark.parametrize("lengths,chunk,pad_to", CASES[:3])
def test_qwen3_dense(lengths, chunk, pad_to):
    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(
        num_hidden_layers=2, max_position_embeddings=64, dms_disable_eviction=True
    )
    _assert_chunked_matches_single_shot(Qwen3ForCausalLMAtom(config).eval(), lengths, chunk, pad_to)


def test_chunk_must_be_a_window_multiple():
    model = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**MW)).eval()
    with pytest.raises(AssertionError, match="multiple of dms_window_size"):
        prefill_in_chunks(model, torch.zeros((1, 9), dtype=torch.long), None, model.get_cache(), 6)


def test_padding_must_be_contiguous():
    model = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**MW)).eval()
    mask = torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1, 1]])
    with pytest.raises(AssertionError, match="contiguous left padding"):
        prefill_in_chunks(model, torch.zeros((1, 9), dtype=torch.long), mask, model.get_cache(), 4)
