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
"""The multi-window keep logit with the one-shot gate's key-side term
(dms_multi_window_key_gate): off = the shipped policy; on with zero parameters =
the same start; prefill + decode = the full prefill."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atom.attention as dms_attention_module
from atom.training.engine import _configure_gradients
from models.qwen3.modeling_qwen3_atom import Qwen3ConfigAtom, Qwen3ForCausalLMAtom
from test_prefill_and_generate import fake_flash_attn_with_kvcache
from helpers import tiny_qwen3_dms_config

GATE = dict(dms_multi_window_enabled=True, dms_multi_window_scorer="qk", dms_multi_window_initial_alpha_bias=0.5,
            dms_multi_window_key_gate=True)


@pytest.fixture(autouse=True)
def _cpu_decode(monkeypatch):
    monkeypatch.setattr(dms_attention_module, "flash_attn_with_kvcache", fake_flash_attn_with_kvcache)


def _run(model, input_ids, split):
    """Full prefill logits, prefix prefill + decode logits of the last token, and the cache CR."""
    with torch.no_grad():
        full = model(input_ids=input_ids, past_key_values=model.get_cache(), use_cache=True).logits[:, -1]
        cache = model.get_cache()
        model(input_ids=input_ids[:, :split], past_key_values=cache, use_cache=True)
        step = None
        for t in range(split, input_ids.size(1)):
            step = model(input_ids=input_ids[:, t : t + 1], past_key_values=cache, use_cache=True).logits[:, -1]
    return full, step, cache.get_cr()


def test_key_gate_requires_multi_window():
    with pytest.raises(AssertionError, match="dms_multi_window_key_gate needs"):
        tiny_qwen3_dms_config(dms_multi_window_key_gate=True)
    cfg = tiny_qwen3_dms_config(dms_multi_window_enabled=True, dms_multi_window_scorer="qk")
    assert cfg.dms_multi_window_key_gate is False


def test_key_gate_trains_the_gate_under_multi_window():
    plain = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(dms_multi_window_enabled=True, dms_multi_window_scorer="qk"))
    _, enabled = _configure_gradients(plain)
    assert not any("dms_proj_alpha" in n for n in enabled)
    gated = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**GATE))
    _, enabled = _configure_gradients(gated)
    assert any(n.endswith("dms_proj_alpha.weight") for n in enabled)


def test_zero_parameters_reproduce_the_plain_multi_window_start():
    torch.manual_seed(1)
    input_ids = torch.randint(0, 32, (1, 13))
    torch.manual_seed(0)
    plain = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(dms_multi_window_enabled=True, dms_multi_window_scorer="qk",
                                                      dms_multi_window_initial_alpha_bias=0.5)).eval()
    torch.manual_seed(0)
    gated = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**GATE)).eval()
    with torch.no_grad():
        for m in (plain, gated):
            m.model.layers[0].self_attn.dms_multi_window_qk_scorer.zero_()
            m.model.layers[0].self_attn.dms_proj_alpha.weight.zero_()
    full_p, step_p, cr_p = _run(plain, input_ids, 9)
    full_g, step_g, cr_g = _run(gated, input_ids, 9)
    torch.testing.assert_close(full_p, full_g)
    torch.testing.assert_close(step_p, step_g)
    assert cr_p == pytest.approx(cr_g)


def test_prefill_decode_matches_full_prefill_with_a_trained_gate():
    torch.manual_seed(2)
    input_ids = torch.randint(0, 32, (1, 13))
    torch.manual_seed(0)
    model = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**GATE)).eval()
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.dms_multi_window_qk_scorer.normal_(std=0.5)
        attn.dms_proj_alpha.weight.normal_(std=0.3)
    full, step, cr = _run(model, input_ids, 9)
    torch.testing.assert_close(full, step, atol=1e-4, rtol=1e-4)
    assert cr > 1.0  # something was evicted, so the biases were exercised


def test_left_padded_batch_matches_solo_rows_with_the_gate():
    """The EMA decider runs over each row's real positions, so a left-padded row
    decides and generates exactly as it does alone."""
    torch.manual_seed(6)
    ids = torch.randint(1, 32, (2, 13))
    pad = 4
    ids[1, :pad] = 0
    mask = torch.ones_like(ids, dtype=torch.bool); mask[1, :pad] = False
    torch.manual_seed(0)
    model = Qwen3ForCausalLMAtom(tiny_qwen3_dms_config(**GATE)).eval()
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.dms_multi_window_qk_scorer.normal_(std=0.8)
        attn.dms_proj_alpha.weight.normal_(std=0.3)

    def run(input_ids, attention_mask, split):
        # left padding needs mask-derived position ids (as the evaluation harness passes them)
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            cache = model.get_cache()
            model(input_ids=input_ids[:, :split], attention_mask=attention_mask[:, :split], position_ids=position_ids[:, :split],
                  past_key_values=cache, use_cache=True)
            out = []
            for t in range(split, input_ids.size(1)):
                out.append(model(input_ids=input_ids[:, t : t + 1], attention_mask=attention_mask[:, : t + 1],
                                 position_ids=position_ids[:, t : t + 1], past_key_values=cache, use_cache=True).logits[:, -1])
        return torch.stack(out, dim=1)

    batched = run(ids, mask, 9)
    solo0 = run(ids[:1], mask[:1], 9)
    solo1 = run(ids[1:, pad:], mask[1:, pad:], 9 - pad)
    torch.testing.assert_close(batched[0], solo0[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(batched[1], solo1[0], atol=1e-4, rtol=1e-4)

