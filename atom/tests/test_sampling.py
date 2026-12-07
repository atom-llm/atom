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
"""The sampling rule (atom.sampling) follows the model's own generation config."""

from types import SimpleNamespace

import torch

from atom.sampling import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, Sampling, sample_next


def _gc(**kw):
    base = dict(do_sample=True, temperature=None, top_p=None, top_k=None, suppress_tokens=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_sampling_reads_the_model_config_and_cli_overrides():
    qwen = Sampling(_gc(temperature=0.6, top_p=0.95, top_k=20))
    assert (qwen.temperature, qwen.top_p, qwen.top_k, qwen.suppress_tokens) == (0.6, 0.95, 20, [])
    suppressing = Sampling(_gc(temperature=1.0, top_p=0.95, top_k=64, suppress_tokens=[258883, 258882]))
    assert (suppressing.temperature, suppressing.top_k, suppressing.suppress_tokens) == (1.0, 64, [258883, 258882])
    assert "generation_config" in suppressing.source
    greedy = Sampling(_gc(temperature=1.0, top_k=64), temperature=0)
    assert greedy.temperature == 0 and greedy.top_k == 64
    fallback = Sampling(SimpleNamespace(do_sample=False))
    assert (fallback.temperature, fallback.top_p, fallback.top_k) == (DEFAULT_TEMPERATURE, DEFAULT_TOP_P, DEFAULT_TOP_K)
    assert "fallback" in fallback.source
    assert Sampling(None).temperature == DEFAULT_TEMPERATURE


def test_sample_next_applies_suppress_top_k_top_p_and_greedy():
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    # greedy picks the max unless it is suppressed
    assert sample_next(logits, Sampling(_gc(), temperature=0), g).item() == 0
    assert sample_next(logits, Sampling(_gc(suppress_tokens=[0]), temperature=0), g).item() == 1
    # top_k 2 at temperature 1, top_p 1: only ids 0 and 1 ever come out
    s = Sampling(_gc(temperature=1.0, top_p=1.0, top_k=2))
    draws = {sample_next(logits, s, g).item() for _ in range(200)}
    assert draws <= {0, 1} and len(draws) == 2
    # top_p tiny at temperature 1 keeps only the most probable token
    s = Sampling(_gc(temperature=1.0, top_p=0.01, top_k=0))
    assert {sample_next(logits, s, g).item() for _ in range(50)} == {0}
    # suppressed tokens never sampled even at high temperature
    s = Sampling(_gc(temperature=5.0, top_p=1.0, top_k=0, suppress_tokens=[0, 1]))
    assert 0 not in {sample_next(logits, s, g).item() for _ in range(300)}
    assert 1 not in {sample_next(logits, s, g).item() for _ in range(300)}
    # the input logits are not modified in place by suppression
    assert logits[0, 0].item() == 5.0

