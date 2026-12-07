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

"""The sampling rule and the decode-loop constants of the repo's own sampler (scripts/rl_rollout.py,
rl.sampler atom), and the model class its exports load with."""

import torch

# fallbacks ONLY for a model dir without do_sample in its generation config
# (Qwen3's shipped values); Sampling reads the model's own file first
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20

# eager decode steps before CUDA-graph capture; they run the exact kernels the
# capture records, which is the warmup stream capture requires
GRAPH_WARM_STEPS = 3

# eager steps between a watermark re-freeze and its re-capture: the first ones
# re-specialize the compiled decode step for the new bucket extent OUTSIDE the
# capture (a recompile inside a capture is the classic capture failure)
REFREEZE_WARM_STEPS = 2


def effective_replay_budget(budgets):
    """Replay budget for the current capture: min over the layers' finite
    budgets (None = every layer unbounded)."""
    finite = [b for b in budgets if b is not None]
    return min(finite) if finite else None


class Sampling:
    """The model's own decoding defaults (generation_config.json: temperature,
    top_p, top_k, suppress_tokens) unless an argument overrides one (the CLI
    takes temperature and top_p); an IT model is evaluated the way it ships. temperature 0 = greedy. Order of the filters as transformers' logits
    processors: suppress, temperature, top_k, top_p."""

    def __init__(self, generation_config, temperature=None, top_p=None, top_k=None):
        gc = generation_config
        shipped = gc is not None and getattr(gc, "do_sample", False)
        self.source = "generation_config.json" if shipped else "fallback (no do_sample in the model's generation config)"
        self.temperature = temperature if temperature is not None else (gc.temperature if shipped and gc.temperature is not None else DEFAULT_TEMPERATURE)
        self.top_p = top_p if top_p is not None else (gc.top_p if shipped and gc.top_p is not None else DEFAULT_TOP_P)
        self.top_k = top_k if top_k is not None else (gc.top_k if shipped and gc.top_k is not None else DEFAULT_TOP_K)
        self.suppress_tokens = list(getattr(gc, "suppress_tokens", None) or []) if gc is not None else []

    def as_dict(self):
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
                "suppress_tokens": self.suppress_tokens, "source": self.source}

    def __repr__(self):
        return f"Sampling({self.as_dict()})"


def sample_next(logits, sampling, generator):
    if sampling.suppress_tokens:
        logits = logits.clone()
        logits[:, sampling.suppress_tokens] = float("-inf")
    if sampling.temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits.float() / sampling.temperature
    # a non-finite logit poisons the WHOLE softmax row (one nan makes every
    # probability nan), which renormalises to nan and makes multinomial raise
    # a device-side assert that kills the run mid-row. Map nan/-inf to -inf so they drop
    # out of the top-k, keep +inf as the largest finite value so it still wins,
    # and give a row with nothing usable left a uniform distribution.
    logits = torch.nan_to_num(logits, nan=float("-inf"), neginf=float("-inf"))
    usable = torch.isfinite(logits).any(-1, keepdim=True)
    logits = torch.where(usable, logits, torch.zeros_like(logits))
    if sampling.top_k and sampling.top_k > 0:
        kth = logits.topk(min(sampling.top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cutoff = sorted_probs.cumsum(-1) - sorted_probs > sampling.top_p
    sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
    # belt and braces: if top-p still leaves a row with no mass, take its most
    # probable token rather than dividing by zero
    totals = sorted_probs.sum(-1, keepdim=True)
    empty = ~torch.isfinite(totals) | (totals <= 0)
    if bool(empty.any()):
        greedy = torch.zeros_like(sorted_probs)
        greedy[:, 0] = 1.0
        sorted_probs = torch.where(empty, greedy, sorted_probs)
        totals = sorted_probs.sum(-1, keepdim=True)
    sorted_probs = sorted_probs / totals
    choice = torch.multinomial(sorted_probs, 1, generator=generator)
    return sorted_idx.gather(-1, choice)


def model_class_for(model_path: str):
    """Repo eviction causal-LM class for an extracted student (qwen3, the only
    family). The repo classes are used directly rather than
    trust_remote_code so the benchmark always runs the code under test."""
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    return Qwen3ForCausalLMAtom
