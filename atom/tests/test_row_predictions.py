# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the rows' helpers (atom/eval/rows.py)."""

import pytest

from atom.eval.rows import fill_context_budget, prediction_entry


def test_every_task_keeps_a_per_item_score_and_string_golds():
    assert prediction_entry("277", "... \\boxed{277}", True, keep_response=False) == {"score": 1.0, "gold": "277"}
    assert prediction_entry({"answer": "5"}, "5", 0.0, keep_response=False) == {"score": 0.0}


def test_judged_rows_keep_gold_and_response():
    entry = prediction_entry(["Mr. Sylvia"], "<think>…</think>Mr. Sylvia", 0.5, keep_response=True)
    assert entry == {"score": 0.5, "gold": ["Mr. Sylvia"], "response": "<think>…</think>Mr. Sylvia"}


def test_fill_context_budget_fills_the_horizon():
    assert fill_context_budget(32768, 65536, 26000) == 32768  # the budget binds
    assert fill_context_budget(32768, 65536, 56000) == 9536  # the horizon binds
    with pytest.raises(SystemExit):
        fill_context_budget(32768, 65536, 65536)
