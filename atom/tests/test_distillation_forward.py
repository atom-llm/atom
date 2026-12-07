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

"""The retrofit's forward (atom.training.engine.distillation_forward) on a stub student: the assistant mask
narrows the KL to the positions whose next token is an assistant token and never reaches the model's forwards,
so the memory-reads loss is the same with and without it."""

from types import SimpleNamespace

import pytest
import torch

import atom.training.engine as engine
from atom.training.engine import distillation_forward

# the eager originals: the tests do not depend on compiled numerics
_ref_distillation_loss = engine.distillation_loss._torchdynamo_orig_callable
_ref_calc_lm_loss = engine.calc_lm_loss._torchdynamo_orig_callable

_VOCAB = 17


class _StubStudent(torch.nn.Module):
    """Records every forward's inputs; returns deterministic logits that
    differ between teacher mode and student mode so the KL is nonzero."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            dms_multi_window_enabled=False,
            num_hidden_layers=2,
            num_key_value_heads=2,
        )
        generator = torch.Generator().manual_seed(0)
        self.table = torch.randn(_VOCAB, _VOCAB, generator=generator)
        self.student_shift = torch.sin(torch.arange(_VOCAB, dtype=torch.float32))
        self.calls = []

    def forward(self, input_ids, attention_mask, dms_state=None, **kwargs):
        self.calls.append(
            {
                "input_ids": input_ids.clone(),
                "attention_mask": attention_mask.clone(),
                "noise": None if dms_state.noise is None else dms_state.noise.clone(),
                "teacher_mode": dms_state.dms_teacher_mode,
                "kwarg_names": sorted(kwargs.keys()),
            }
        )
        logits = self.table[input_ids]
        if not dms_state.dms_teacher_mode:
            logits = logits + self.student_shift
        return SimpleNamespace(
            logits=logits,
            dms_loss=torch.tensor(0.5),
            dms_frac_closed=torch.tensor(0.25),
            dms_memory_reads_loss=torch.tensor(1.23),
            dms_simulated_attention_interactions=None,
        )


def _run_forward(distill_mask, batch=1, length=12, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(engine, "distillation_loss", _ref_distillation_loss)
        monkeypatch.setattr(engine, "calc_lm_loss", _ref_calc_lm_loss)
    student = _StubStudent()
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, _VOCAB, (batch, length), generator=generator)
    result = distillation_forward(
        student_model=student,
        input_ids=input_ids,
        attention_mask=torch.ones(batch, length, dtype=torch.bool),
        dms_schedule=lambda step: (0.5, 2.0),
        process_index=0,
        tokenizer=SimpleNamespace(eos_token_id=_VOCAB + 1),
        current_step=3,
        grad_acc_step=0,
        process_vocab_using_chunk=7,
        forward_fn_kwargs_student={},
        distill_mask=distill_mask,
    )
    return result, student


class TestEngineMask:
    def _mask(self, length=12):
        mask = torch.zeros(1, length, dtype=torch.bool)
        mask[0, 4:7] = True
        mask[0, 9:11] = True
        return mask

    def test_model_inputs_identical_with_and_without_mask(self, monkeypatch):
        """The scope guarantee, asserted: the mask changes NOTHING the model
        sees (input_ids, attention_mask, noise, kwargs) — so the memory-reads
        loss, computed inside the model, is bit-identical by construction."""
        result_plain, stub_plain = _run_forward(None, monkeypatch=monkeypatch)
        result_masked, stub_masked = _run_forward(self._mask(), monkeypatch=monkeypatch)

        assert len(stub_plain.calls) == len(stub_masked.calls) == 2
        for call_plain, call_masked in zip(stub_plain.calls, stub_masked.calls):
            assert torch.equal(call_plain["input_ids"], call_masked["input_ids"])
            assert torch.equal(call_plain["attention_mask"], call_masked["attention_mask"])
            if call_plain["noise"] is None:
                assert call_masked["noise"] is None  # teacher-mode call
            else:
                assert torch.equal(call_plain["noise"], call_masked["noise"])
            assert call_plain["teacher_mode"] == call_masked["teacher_mode"]
            assert "distill_mask" not in call_masked["kwarg_names"]
        torch.testing.assert_close(
            result_plain["dms_memory_reads_loss"], result_masked["dms_memory_reads_loss"]
        )
        # while the KL itself narrows
        assert not torch.isclose(
            result_plain["distil_loss"], result_masked["distil_loss"]
        )

    def test_mask_applies_target_side(self, monkeypatch):
        """Supervised positions = positions whose NEXT token is assistant:
        the completion-only convention (prediction OF the first answer token
        included, nothing after the end marker)."""
        mask = self._mask()
        result, _ = _run_forward(mask, monkeypatch=monkeypatch)
        expected = torch.zeros_like(mask)
        expected[:, :-1] = mask[:, 1:]
        assert result["positions_for_loss_calculation"].item() == expected.sum().item()
        assert result["assistant_tokens"].item() == mask.sum().item()

    def test_span_lm_metric_emitted_and_matches_reference(self, monkeypatch):
        mask = self._mask()
        result, stub = _run_forward(mask, monkeypatch=monkeypatch)
        assert "detached_span_lm_loss" in result
        input_ids = stub.calls[0]["input_ids"]
        student_logits = stub.table[input_ids] + stub.student_shift
        attention = torch.ones_like(mask)
        eos = torch.ones_like(mask)
        reference = _ref_calc_lm_loss(
            student_logits, input_ids, attention, eos, span_target_mask=mask
        )
        torch.testing.assert_close(result["detached_span_lm_loss"], reference)
        # the full det_lm metric is unchanged by the mask
        plain, _ = _run_forward(None, monkeypatch=monkeypatch)
        torch.testing.assert_close(result["detached_lm_loss"], plain["detached_lm_loss"])

    def test_masked_batch_gt_one_refused(self, monkeypatch):
        mask = torch.zeros(2, 12, dtype=torch.bool)
        mask[:, 5] = True
        with pytest.raises(AssertionError, match="per_device_train_batch_size"):
            _run_forward(mask, batch=2, monkeypatch=monkeypatch)


class TestCalcLmLossSpanVariant:
    def test_matches_manual_masked_ce(self):
        generator = torch.Generator().manual_seed(4)
        logits = torch.randn(2, 9, _VOCAB, generator=generator)
        input_ids = torch.randint(0, _VOCAB, (2, 9), generator=generator)
        attention = torch.rand(2, 9, generator=generator) > 0.1
        eos = torch.rand(2, 9, generator=generator) > 0.1
        span = torch.rand(2, 9, generator=generator) > 0.5

        result = _ref_calc_lm_loss(logits, input_ids, attention, eos, span_target_mask=span)

        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        target_logp = logp.gather(-1, input_ids[:, 1:, None])[:, :, 0]
        valid = attention[:, :-1] & attention[:, 1:] & eos[:, :-1] & span[:, 1:]
        expected = -(target_logp * valid).sum() / valid.sum().clamp_min(1)
        torch.testing.assert_close(result, expected.to(result.dtype), rtol=1e-5, atol=1e-6)
