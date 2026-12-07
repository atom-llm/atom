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
"""The retrofit through the chunked trainer (chunked_training.retrofit): the
base frozen, the eviction policy alone trained, the supervised tokens' loss
the KL(student || teacher) to the model run dense on the whole row. The
chunked step's loss is that KL computed from whole-row logits, its chunked
exact gradient the one-chunk gradient, and a policy that evicts nothing
gives a zero loss."""

import pytest
import torch

import atom.training.engine as engine_module
from atom.chunked_training import ChunkedTrainingConfig
from atom.core import AtomTrainingStateAux
from atom.training.engine import ModifiedTrainer, causal_lm_transition_mask
from helpers import _eager
from test_exact_carry_gradient_mw import L, NO_ROW, _close, _gap, _grads, _inputs, _parts

RETROFIT = dict(retrofit=True, lora_enabled=False)


@pytest.fixture(autouse=True)
def _eager_attention(monkeypatch):
    _eager(monkeypatch)


def _step(chunk_size, exact, valid, first_target, schedule=NO_ROW, **chunked):
    model, wrapper, fake = _parts(chunk_size, 0.0, exact, "tiled", schedule, **RETROFIT, **chunked)
    with torch.no_grad():  # sharper next-token distributions: a KL well above rounding
        model.get_output_embeddings().weight.mul_(30.0)
    ModifiedTrainer.training_step(fake, wrapper, _inputs(valid, first_target))
    return model, _grads(model), dict(wrapper.trainer_state.logs)


@pytest.mark.parametrize("first_target,valid", [(13, L), (1, L), (6, 11)])
def test_the_chunked_loss_is_the_whole_row_kl_and_only_the_policy_trains(monkeypatch, first_target, valid):
    """One chunk: the logged loss is KL(student || teacher) over the supervised
    transitions, the teacher's logits those of the model's own dense
    (teacher-mode) forward; no base parameter takes a gradient. Chunks of 4
    with the exact carry gradient: the same loss and gradient."""
    student_logits = []
    loss_fn = engine_module.chunked_causal_lm_loss
    monkeypatch.setattr(engine_module, "chunked_causal_lm_loss", lambda **kw: (
        student_logits.append(kw["logits"].detach()), loss_fn(**kw))[1])
    model, full, logs = _step(L, False, valid, first_target)
    assert full and all("dms_" in name for name in full), sorted(full)
    assert any("qk_scorer" in name for name in full) and any("dms_proj_alpha" in name for name in full)

    inputs = _inputs(valid, first_target)
    ids, attention = inputs["input_ids"], inputs["attention_mask"]
    config = model.config
    with torch.no_grad():
        teacher = model(ids[:, :valid], attention[:, :valid], dms_state=AtomTrainingStateAux(
            target_frac_to_close=None, current_step=0, grad_acc_step=0, process_index=0, noise=None,
            right_padding_size=0, kv_cache_shape=(config.num_hidden_layers, 1, config.num_key_value_heads, valid),
            dms_teacher_mode=True,
        )).logits
    transitions = causal_lm_transition_mask(ids, attention, 2, target_mask=inputs["distill_mask"])[0]
    student = torch.log_softmax(student_logits[0][0, : L - 1][transitions].float(), dim=-1)
    reference = torch.log_softmax(teacher[0, : valid - 1].float()[transitions[: valid - 1]], dim=-1)
    kl = (student.exp() * (student - reference)).sum(dim=-1).mean()
    assert kl > 1e-4, "the policy evicts nothing: the comparison is empty"
    assert logs["distil_loss"] == pytest.approx(float(kl), rel=1e-4)
    assert logs["loss"] == pytest.approx(float(kl), rel=1e-4)  # the hinge is off

    _, exact, exact_logs = _step(4, True, valid, first_target)
    assert _close(exact, full), _gap(exact, full)
    assert exact_logs["distil_loss"] == pytest.approx(logs["distil_loss"], rel=1e-5)
    assert exact_logs["dms_exact_keep_mismatch"] == 0 and exact_logs["dms_exact_kv_mismatch"] == 0


def test_a_policy_that_evicts_nothing_gives_a_zero_loss(monkeypatch):
    """Under the evaluation rule's forward a policy that keeps every token is
    the teacher: the KL of every chunk is zero. With the teacher's rows shifted
    by one transition it is not (the chunks read their own rows)."""
    def step():
        model, wrapper, fake = _parts(4, 0.0, True, "tiled", NO_ROW, **RETROFIT, eval_rule_forward=True)
        with torch.no_grad():
            for layer in model.model.layers:  # keep logits far on the keep side
                layer.self_attn.dms_multi_window_qk_scorer.zero_()
                layer.self_attn.dms_proj_alpha.weight.zero_()
                layer.self_attn.dms_multi_window_initial_alpha_bias = 50.0
        ModifiedTrainer.training_step(fake, wrapper, _inputs(L, 3))
        return wrapper.trainer_state.logs["distil_loss"]

    assert abs(step()) < 1e-6
    hidden = engine_module.ChunkedExtendModel.teacher_hidden
    monkeypatch.setattr(engine_module.ChunkedExtendModel, "teacher_hidden",
                        lambda self, *args: hidden(self, *args).roll(1, dims=0))
    assert step() > 1e-4


def test_the_reads_law_exponent_ramps_from_one():
    config = ChunkedTrainingConfig(chunk_size=4, reads_law_exponent=0.5, reads_law_ramp_steps=4)
    assert [config.reads_law_exponent_at(s) for s in (0, 1, 4, 9)] == [1.0, 0.875, 0.5, 0.5]
    assert ChunkedTrainingConfig(chunk_size=4, reads_law_exponent=0.5).reads_law_exponent_at(0) == 0.5


def test_the_retrofit_needs_the_frozen_base_layout():
    base = dict(chunk_size=4, arm="mw", loss_on_assistant_only=True, retrofit=True)
    ChunkedTrainingConfig(**base, lora_enabled=False)
    for wrong in (dict(), dict(lora_enabled=False, shared_prompt_groups=2),
                  dict(lora_enabled=False, loss_on_assistant_only=False)):
        with pytest.raises(AssertionError, match="retrofit"):
            ChunkedTrainingConfig(**{**base, **wrong})
