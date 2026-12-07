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

"""Memory-event counters for multi-window inference (diagnostic, eager only).

Positions are row-local (0 = the row's first real token). A token at position
k has its c-th window crossing land at position k + c*W. Per page-batch row
(batch * kv heads) a `MultiWindowMemoryStats` accumulates

- ``due[c]``: tokens still resident when their crossing c lands
  (c >= 1; index 0 unused);
- ``evicted[c]``: tokens released at crossing c;
- ``occupancy[m, b]``: resident tokens from source window b (positions
  [b*W, (b+1)*W)) right after position m*W was processed.

Prefill events are derived from the exact per-token death positions the
single-shot prefill computes; decode events from the enforcement mask of
every step (the same predicate the compiled decode step applies). Survival
after c crossings is prod_{c' <= c} (1 - evicted[c'] / due[c']), an
exposure-adjusted (Kaplan-Meier) estimate, since later crossings land inside
fewer sequences. Counting never touches cache state.
"""

import math

import torch

LOG_HALF = math.log(0.5)  # the compiled decode step's eviction threshold


class MultiWindowMemoryStats:
    def __init__(
        self, page_batch: int, window: int, max_context_length: int, device
    ):
        self.window = int(window)
        # time bins m and source bins b both range over [0, max_context_length // W]
        self.bins = max_context_length // self.window + 2
        self.heads = None  # kv heads per batch element, set by the cache layer
        self.due = torch.zeros((page_batch, self.bins), dtype=torch.int64, device=device)
        self.evicted = torch.zeros_like(self.due)
        # the same events restricted to GENERATED tokens (original position at
        # or past the row's prompt length); prompt-origin = total - generated.
        # Prefill events are prompt-origin by construction.
        self.due_gen = torch.zeros_like(self.due)
        self.evicted_gen = torch.zeros_like(self.due)
        self.prompt_len = torch.zeros((page_batch,), dtype=torch.int64, device=device)
        self.occupancy = torch.zeros(
            (page_batch, self.bins, self.bins), dtype=torch.int64, device=device
        )

    # ------------------------------------------------------------------
    # prefill: every crossing landing inside the prompt, from death positions
    # ------------------------------------------------------------------

    def record_prefill(self, death: torch.Tensor, lengths: torch.Tensor):
        """death: [P, L] row-local first position whose query cannot read the
        token (any value > length - 1 means it survives the prompt);
        lengths: [P] true row lengths. Positions k >= length are padding."""
        page_batch, seq_len = death.shape
        assert page_batch == self.due.size(0)
        W = self.window
        death = death.to(torch.int64)
        self.prompt_len = lengths.to(torch.int64).to(self.prompt_len.device)
        k = torch.arange(seq_len, device=death.device, dtype=torch.int64)[None, :]
        last = lengths.to(torch.int64)[:, None] - 1
        valid = k <= last
        # crossings landing at or before the last prompt position
        n_exposed = torch.where(valid, (last - k).clamp(min=0) // W, -1)
        died_inside = valid & (death <= last)
        # death = k + c*W by construction, so this division is exact
        c_death = torch.where(died_inside, (death - k) // W, self.bins)
        last_due = torch.minimum(c_death, n_exposed)  # -1: never due
        hist = torch.zeros(
            (page_batch, self.bins + 1), dtype=torch.int64, device=death.device
        )
        hist.scatter_add_(1, last_due + 1, torch.ones_like(last_due))
        hist = hist[:, 1:]  # drop the never-due bucket
        # due[c] = number of tokens whose last due crossing is >= c (c >= 1)
        due = hist.flip(1).cumsum(1).flip(1)
        due[:, 0] = 0
        self.due += due
        self.evicted.scatter_add_(
            1, c_death.clamp(max=self.bins - 1), died_inside.to(torch.int64)
        )

        # occupancy: token k is resident at time m*W for ceil(k/W) <= m and
        # m*W < death, capped at the last time bin inside the prompt
        m_start = (k + W - 1) // W
        m_last = last // W
        m_end = torch.where(died_inside, (death + W - 1) // W - 1, m_last)
        m_end = torch.minimum(m_end, m_last)
        contributes = valid & (m_start <= m_end)
        b = k // W
        diff = torch.zeros(
            (page_batch, (self.bins + 1) * self.bins), dtype=torch.int64, device=death.device
        )
        src = contributes.to(torch.int64)
        start_idx = (m_start * self.bins + b).clamp(max=diff.size(1) - 1)
        end_idx = ((m_end + 1) * self.bins + b).clamp(max=diff.size(1) - 1)
        diff.scatter_add_(1, start_idx.expand(page_batch, -1), src)
        diff.scatter_add_(1, end_idx.expand(page_batch, -1), -src)
        diff = diff.view(page_batch, self.bins + 1, self.bins).cumsum(1)
        self.occupancy += diff[:, : self.bins]

    # ------------------------------------------------------------------
    # decode: one call before and one after each enforcement step
    # ------------------------------------------------------------------

    def record_decode_events(
        self,
        positions: torch.Tensor,  # [P] position of the token being appended
        orig_pos: torch.Tensor,  # [P, cap]
        log_retention: torch.Tensor,  # [P, cap]
        cache_seq_lengths: torch.Tensor,  # [P]
    ):
        cap = orig_pos.size(1)
        idx = torch.arange(cap, device=orig_pos.device, dtype=torch.int32)
        valid = idx[None, :] < cache_seq_lengths[:, None]
        age = positions[:, None].to(torch.int64) - orig_pos.to(torch.int64)
        due = valid & (age >= self.window) & (age % self.window == 0)
        c = torch.where(due, age // self.window, 0).clamp(max=self.bins - 1)
        self.due.scatter_add_(1, c, due.to(torch.int64))
        evict = due & (log_retention < LOG_HALF)
        self.evicted.scatter_add_(1, c, evict.to(torch.int64))
        gen = orig_pos.to(torch.int64) >= self.prompt_len[:, None]
        self.due_gen.scatter_add_(1, c, (due & gen).to(torch.int64))
        self.evicted_gen.scatter_add_(1, c, (evict & gen).to(torch.int64))

    def record_decode_occupancy(
        self,
        positions: torch.Tensor,  # [P] position just processed (appended)
        orig_pos: torch.Tensor,
        cache_seq_lengths: torch.Tensor,
    ):
        cap = orig_pos.size(1)
        idx = torch.arange(cap, device=orig_pos.device, dtype=torch.int32)
        valid = idx[None, :] < cache_seq_lengths[:, None]
        pos = positions.to(torch.int64)
        at_bin = (pos % self.window == 0)[:, None]
        m = (pos // self.window).clamp(max=self.bins - 1)[:, None]
        b = (orig_pos.to(torch.int64) // self.window).clamp(min=0, max=self.bins - 1)
        flat = (m * self.bins + b).expand_as(b)
        src = (valid & at_bin).to(torch.int64)
        self.occupancy.view(self.due.size(0), -1).scatter_add_(1, flat, src)

    def export(self) -> dict:
        return {
            "due": self.due.cpu(),
            "evicted": self.evicted.cpu(),
            "occupancy": self.occupancy.cpu(),
            "due_gen": self.due_gen.cpu(),
            "evicted_gen": self.evicted_gen.cpu(),
        }
