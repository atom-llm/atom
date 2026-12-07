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
"""The memory-reads hinge (dms_memory_reads_hinge): per row, weight * max(0, reads -
1 / target_cr). Its value is the evaluation rule's reads (no noise, the inference
temperature: the evictions the inference caches make), whatever the training noise;
its gradient is the noisy straight-through reads'; rows at or below the target pass
nothing, also exactly at the target. The RefMem / one-shot twins at the 8x target differ
only in multi_window_* (the RefMem arm draws one noise value per key, the one-shot gate's),
warm the learning rate up over 100 steps, anneal the target to step 476 and then decay
the learning rate."""

import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atom.attention as dms_attention
from atom.core import AtomTrainingStateAux
from atom.training.engine import dms_schedule, get_dms_noise, get_gumbel_dist, get_multi_window_dms_noise
from models.qwen3.modeling_qwen3_atom import Qwen3ConfigAtom, Qwen3ForCausalLMAtom
from helpers import tiny_qwen3_dms_config

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = 0.7
# unsaturated gates (logits of order one at tau 1) so the noise flips decisions and gradients flow
ARMS = {
    "mw": dict(dms_multi_window_enabled=True, dms_multi_window_scorer="qk", dms_multi_window_initial_alpha_bias=0.5,
               dms_multi_window_score_scale=1.0, dms_multi_window_key_gate=True, dms_alpha_scale=1.0,
               dms_initial_alpha_offset=0.0, dms_tau=1.0, dms_memory_reads_loss_weight=WEIGHT),
    "sw": dict(dms_alpha_scale=1.0, dms_initial_alpha_offset=0.0, dms_tau=1.0, dms_memory_reads_loss_weight=WEIGHT),
}
MW_CFG, SW_CFG = "configs/qwen3_4b_mw_c32768_cr4_gate.yaml", "configs/qwen3_4b_sw_c32768_cr4.yaml"


def _ids(rows):
    return torch.randint(0, 32, (2, 16), generator=torch.Generator().manual_seed(1))[rows]


def _step(monkeypatch, arm, hinge, target_frac, noise_scale=1.0, step=3, rows=slice(None), extra=None):
    """One training forward of a tiny student with learned gates over 16 tokens (3
    crossings at W = 4); returns the output and the gradient of dms_loss on the gates."""
    monkeypatch.setattr(dms_attention, "flex_attention", lambda query, key, value, **_kw: torch.zeros_like(query))
    monkeypatch.setattr(torch, "compile", lambda fn, **_kw: fn)
    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(**{**ARMS[arm], **(extra or {})}, dms_memory_reads_hinge=hinge)
    model = Qwen3ForCausalLMAtom(config).train()
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.dms_proj_alpha.weight.normal_(0, 0.3)
        if arm == "mw":
            attn.dms_multi_window_qk_scorer.normal_(0, 0.5)
    input_ids = _ids(rows)
    batch = input_ids.size(0)
    state = AtomTrainingStateAux(dms_teacher_mode=False, target_frac_to_close=target_frac, current_step=step, grad_acc_step=0,
                                process_index=0, noise=None, right_padding_size=0,
                                kv_cache_shape=(config.num_hidden_layers, batch, config.num_key_value_heads, 16))
    dist = get_gumbel_dist(dtype=torch.float32, device=input_ids.device)
    state.noise = noise_scale * get_dms_noise(dist=dist, device=input_ids.device, dms_state=state)
    if arm == "mw":
        state.multi_window_noise = noise_scale * get_multi_window_dms_noise(
            dist=dist, device=input_ids.device, dms_state=state, window_size=config.dms_window_size)
    out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids, dtype=torch.bool), dms_state=state)
    gates = [attn.dms_proj_alpha.weight] + ([attn.dms_multi_window_qk_scorer] if arm == "mw" else [])
    grads = torch.autograd.grad(out.dms_loss, gates, allow_unused=True)
    return out, [torch.zeros_like(p) if g is None else g for p, g in zip(gates, grads)]


def test_hinge_default_off_and_validated():
    assert tiny_qwen3_dms_config().dms_memory_reads_hinge is False
    with pytest.raises(AssertionError, match="dms_memory_reads_hinge needs"):
        tiny_qwen3_dms_config(dms_memory_reads_hinge=True)  # no reads weight


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_value_is_the_evaluation_rule_reads_whatever_the_noise(monkeypatch, arm):
    hinge_a, _ = _step(monkeypatch, arm, True, 0.5, step=3)
    hinge_b, _ = _step(monkeypatch, arm, True, 0.5, step=4)
    clean, _ = _step(monkeypatch, arm, False, 0.5, noise_scale=0.0)  # the noise-free training reads = the evaluation rule
    noisy, _ = _step(monkeypatch, arm, False, 0.5, step=3)
    torch.testing.assert_close(hinge_a.dms_memory_reads_loss, clean.dms_memory_reads_loss, rtol=0, atol=0)
    torch.testing.assert_close(hinge_b.dms_memory_reads_loss, clean.dms_memory_reads_loss, rtol=0, atol=0)
    assert not torch.equal(noisy.dms_memory_reads_loss, clean.dms_memory_reads_loss), "the noise must move the training reads"
    assert clean.dms_memory_reads_loss < 1, "the evaluation rule must evict something"


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_active_rows_pass_the_noisy_straight_through_gradient(monkeypatch, arm):
    hinge, g_hinge = _step(monkeypatch, arm, True, 0.99)  # target reads 0.01, below the local window's floor
    plain, g_plain = _step(monkeypatch, arm, False, 0.99)
    assert any(g.abs().max() > 0 for g in g_plain)
    for a, b in zip(g_hinge, g_plain):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(hinge.dms_loss, WEIGHT * (hinge.dms_memory_reads_loss - (1 - 0.99)))


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_the_hinge_is_per_row(monkeypatch, arm):
    r0 = _step(monkeypatch, arm, True, 0.5, rows=slice(0, 1))[0].dms_memory_reads_loss
    r1 = _step(monkeypatch, arm, True, 0.5, rows=slice(1, 2))[0].dms_memory_reads_loss
    assert r0 != r1
    target = float(r0 + r1) / 2  # one row above the target, one below: the batch mean sits on it
    both, grads = _step(monkeypatch, arm, True, 1 - target)
    torch.testing.assert_close(both.dms_loss, WEIGHT * (torch.maximum(r0, r1) - target) / 2)
    assert any(g.abs().max() > 0 for g in grads)


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_rows_at_or_below_the_target_pass_nothing(monkeypatch, arm):
    out, grads = _step(monkeypatch, arm, True, 0.0)  # target reads 1 = dense
    assert out.dms_memory_reads_loss < 1
    assert out.dms_loss == 0 and all(not g.any() for g in grads)


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_rows_exactly_at_the_target_pass_nothing(monkeypatch, arm):
    # a dense evaluation rule under noisy training decisions at a dense target: the hinge
    # argument is exactly zero, so no gradient, however far the noisy reads are from it
    margin = {"mw": {"dms_multi_window_initial_alpha_bias": 50.0}, "sw": {"dms_initial_alpha_offset": 50.0}}[arm]
    out, grads = _step(monkeypatch, arm, True, 0.0, noise_scale=100.0, extra=margin)
    assert torch.all(out.dms_memory_reads_loss == 1)
    assert out.dms_loss == 0 and all(not g.any() for g in grads)


def test_target_schedule_then_learning_rate_decay(tmp_path):
    from transformers import TrainingArguments, get_scheduler

    cfg = yaml.safe_load((ROOT / MW_CFG).read_text())
    d, tr = cfg["dms"], cfg["hf_trainer"]
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=tr["max_steps"], learning_rate=tr["learning_rate"],
                             warmup_steps=tr["warmup_steps"], lr_scheduler_type=tr["lr_scheduler_type"],
                             lr_scheduler_kwargs=tr["lr_scheduler_kwargs"], report_to=[])
    sched = [dms_schedule(s, args, d["initial_cr"], d["final_cr"], d["final_step"]) for s in (0, 238, 476, 544)]
    assert [cr for _, cr in sched] == pytest.approx([1.0, 2.5, 4.0, 4.0])
    assert [1 - frac for frac, _ in sched] == pytest.approx([1.0, 1 / 2.5, 1 / 4, 1 / 4])  # the hinge's target reads
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=args.learning_rate)
    sch = get_scheduler(args.lr_scheduler_type, opt, num_warmup_steps=args.get_warmup_steps(args.max_steps),
                        num_training_steps=args.max_steps, scheduler_specific_kwargs=args.lr_scheduler_kwargs)
    ratios = []
    for _ in range(args.max_steps + 1):
        ratios.append(sch.get_last_lr()[0] / args.learning_rate)
        opt.step()
        sch.step()
    assert ratios[0] == pytest.approx(0.1) and all(a < b for a, b in zip(ratios[:100], ratios[1:101]))  # warmup
    assert ratios[100:477] == pytest.approx([1.0] * 377)  # the rest of the ramp at the full rate
    assert all(a > b for a, b in zip(ratios[476:], ratios[477:]))  # then a cosine decay over the held target
    assert ratios[544] == pytest.approx(0.1)


def test_the_twins_differ_only_in_the_memory():
    mw, sw = (yaml.safe_load((ROOT / c).read_text()) for c in (MW_CFG, SW_CFG))
    assert mw["hf_trainer"]["warmup_steps"] == 100
    assert set(sw["hf_trainer"]) == set(mw["hf_trainer"])
    assert {k for k in mw["hf_trainer"] if sw["hf_trainer"][k] != mw["hf_trainer"][k]} == {"run_name", "output_dir"}
    assert mw["data"] == {**sw["data"], "multi_window_noise_scheme": "shared_per_key"}
    assert sw["model"] == mw["model"]
    assert {k: v for k, v in mw["dms"].items() if not k.startswith("multi_window_")} == {k: v for k, v in sw["dms"].items() if not k.startswith("multi_window_")}
    assert mw["hf_trainer"]["run_name"].startswith("mw-4b-cr4") and sw["hf_trainer"]["run_name"].startswith("sw-4b-cr4")
    for c in (mw, sw):
        config = Qwen3ConfigAtom(**{f"dms_{k}": v for k, v in c["dms"].items() if k not in ("initial_cr", "final_cr", "final_step")})
        assert config.dms_memory_reads_hinge and config.dms_memory_reads_loss_weight == 1.0
