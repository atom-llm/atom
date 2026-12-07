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
"""The rows' helpers; no torch."""


def prediction_entry(gold, response: str, score: float, keep_response: bool) -> dict:
    """One per-item record of a row, in prediction order (the order of the
    token sidecar): the item's score always, so paired per-item comparisons
    between arms never need a rerun; the gold when it is a string; the gold
    and the response where the judge reads them back (keep_response)."""
    entry = {"score": float(score)}
    if isinstance(gold, str) or keep_response:
        entry["gold"] = gold
    if keep_response:
        entry["response"] = response
    return entry


def fill_context_budget(max_new_tokens: int, horizon: int, prompt_len: int) -> int:
    """The generation budget under a horizon for a prompt of prompt_len tokens:
    the room left under the horizon, never more than max_new_tokens."""
    budget = min(max_new_tokens, horizon - prompt_len)
    if budget <= 0:
        raise SystemExit(f"a prompt of {prompt_len} tokens leaves {budget} under the horizon {horizon}")
    return budget
