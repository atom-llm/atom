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

"""CPU tests for chunked_distillation_and_lm_loss: sequence-chunked loss from
hidden states must match the dense reference (engine.distillation_loss +
engine.calc_lm_loss on full logits) in VALUE and in GRADIENT wrt the student
hidden states, for ragged chunk boundaries and logit softcapping."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from atom.core import chunked_distillation_and_lm_loss
from atom.training.engine import calc_lm_loss, distillation_loss

# eager originals: the compiled wrappers are slow to trace on CPU and the
# comparison must not depend on inductor numerics
ref_distillation_loss = distillation_loss._torchdynamo_orig_callable
ref_calc_lm_loss = calc_lm_loss._torchdynamo_orig_callable

B, L, H, V = 2, 33, 16, 50


def make_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    student_hidden = torch.randn(B, L, H, generator=g)
    teacher_hidden = torch.randn(B, L, H, generator=g)
    weight = torch.randn(V, H, generator=g) / H**0.5
    input_ids = torch.randint(0, V, (B, L), generator=g)
    attention_mask = torch.rand(B, L, generator=g) > 0.15
    eos_mask = torch.rand(B, L, generator=g) > 0.1
    distill_loss_mask = torch.logical_and(attention_mask, eos_mask)
    return student_hidden, teacher_hidden, weight, input_ids, attention_mask, eos_mask, distill_loss_mask


def make_logits_fn(weight, softcap):
    def compute_logits(hidden):
        logits = hidden @ weight.T
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap)
        return logits

    return compute_logits


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("seq_chunk,vocab_chunk", [(7, 13), (L, V), (8, 64), (100, 7)])
def test_matches_dense_reference_values_and_grads(softcap, seq_chunk, vocab_chunk):
    (student_hidden, teacher_hidden, weight, input_ids,
     attention_mask, eos_mask, distill_loss_mask) = make_inputs(seed=0)
    fn = make_logits_fn(weight, softcap)

    h_ref = student_hidden.clone().requires_grad_(True)
    ref_kl = ref_distillation_loss(
        fn(h_ref), fn(teacher_hidden), distill_loss_mask, vocab_chunk
    )
    ref_kl.backward()
    ref_lm = ref_calc_lm_loss(
        fn(student_hidden), input_ids, attention_mask, eos_mask
    )

    h_chk = student_hidden.clone().requires_grad_(True)
    chk_kl, chk_lm, chk_span = chunked_distillation_and_lm_loss(
        student_hidden=h_chk,
        teacher_hidden=teacher_hidden,
        compute_logits_fn=fn,
        input_ids=input_ids,
        distill_loss_mask=distill_loss_mask,
        attention_mask=attention_mask,
        eos_mask=eos_mask,
        seq_chunk=seq_chunk,
        vocab_chunk=vocab_chunk,
    )
    chk_kl.backward()

    torch.testing.assert_close(chk_kl, ref_kl, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chk_lm, ref_lm, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(h_chk.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
    assert not chk_lm.requires_grad, "lm metric must be detached"
    assert chk_span is None, "no span_lm_mask given: span metric must be None"


@pytest.mark.parametrize("seq_chunk", [7, L, 100])
def test_span_lm_metric_matches_dense_reference(seq_chunk):
    """The assistant-span det_lm variant must equal calc_lm_loss with
    span_target_mask on full logits, and must not perturb the other returns."""
    (student_hidden, teacher_hidden, weight, input_ids,
     attention_mask, eos_mask, distill_loss_mask) = make_inputs(seed=3)
    g = torch.Generator().manual_seed(7)
    span_mask = torch.rand(B, L, generator=g) > 0.6
    fn = make_logits_fn(weight, 30.0)

    ref_span = ref_calc_lm_loss(
        fn(student_hidden), input_ids, attention_mask, eos_mask,
        span_target_mask=span_mask,
    )
    base_kl, base_lm, _ = chunked_distillation_and_lm_loss(
        student_hidden=student_hidden,
        teacher_hidden=teacher_hidden,
        compute_logits_fn=fn,
        input_ids=input_ids,
        distill_loss_mask=distill_loss_mask,
        attention_mask=attention_mask,
        eos_mask=eos_mask,
        seq_chunk=seq_chunk,
        vocab_chunk=13,
    )
    chk_kl, chk_lm, chk_span = chunked_distillation_and_lm_loss(
        student_hidden=student_hidden,
        teacher_hidden=teacher_hidden,
        compute_logits_fn=fn,
        input_ids=input_ids,
        distill_loss_mask=distill_loss_mask,
        attention_mask=attention_mask,
        eos_mask=eos_mask,
        seq_chunk=seq_chunk,
        vocab_chunk=13,
        span_lm_mask=span_mask,
    )

    torch.testing.assert_close(chk_span, ref_span, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chk_kl, base_kl, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(chk_lm, base_lm, rtol=1e-6, atol=1e-7)
    assert not chk_span.requires_grad, "span metric must be detached"


def test_rejects_undetached_teacher():
    (student_hidden, teacher_hidden, weight, input_ids,
     attention_mask, eos_mask, distill_loss_mask) = make_inputs(seed=1)
    with pytest.raises(AssertionError, match="detached"):
        chunked_distillation_and_lm_loss(
            student_hidden=student_hidden.requires_grad_(True),
            teacher_hidden=teacher_hidden.requires_grad_(True),
            compute_logits_fn=make_logits_fn(weight, None),
            input_ids=input_ids,
            distill_loss_mask=distill_loss_mask,
            attention_mask=attention_mask,
            eos_mask=eos_mask,
            seq_chunk=7,
            vocab_chunk=13,
        )


def test_no_grad_flows_to_teacher_path():
    (student_hidden, teacher_hidden, weight, input_ids,
     attention_mask, eos_mask, distill_loss_mask) = make_inputs(seed=2)
    h = student_hidden.clone().requires_grad_(True)
    kl, _, _ = chunked_distillation_and_lm_loss(
        student_hidden=h,
        teacher_hidden=teacher_hidden,
        compute_logits_fn=make_logits_fn(weight, 30.0),
        input_ids=input_ids,
        distill_loss_mask=distill_loss_mask,
        attention_mask=attention_mask,
        eos_mask=eos_mask,
        seq_chunk=5,
        vocab_chunk=V,
    )
    kl.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
