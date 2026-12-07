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
"""scripts/memagent_decode_probe.py end to end on the RL tests' tiny pool, the engine replaced by a
scripted one: every prompt is read in chunks, a turn's memory is its text after </think>, a turn
capped inside its thinking keeps the previous memory, the final turn sees the problem and the memory
alone, and the records score with rl_rollout.golongrl_reward."""
import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]


class Scripted:
    """Memory turns: a closed thinking and a memory naming the turn, except every third turn, capped inside
    its thinking; final turns: a boxed answer. Records every prompt and budget."""

    def __init__(self):
        self.calls, self.memory_turns = [], 0

    def close(self):
        self.closed = True

    async def one(self, prompt, budget):
        self.calls.append((prompt, budget))
        if "Updated memory:" in prompt:
            self.memory_turns += 1
            if self.memory_turns % 3 == 0:
                return {"text": "still thinking", "output_tokens": budget, "input_tokens": len(prompt) // 4,
                        "finish": "length"}
            return {"text": f"reading</think>\nnote {self.memory_turns}: the code is seven.",
                    "output_tokens": 12, "input_tokens": len(prompt) // 4, "finish": "stop"}
        return {"text": "so</think>\nThe code is \\boxed{seven}.", "output_tokens": 9,
                "input_tokens": len(prompt) // 4, "finish": "stop"}


def test_the_probe_reads_every_prompt_in_chunks_and_keeps_the_memory_after_the_thinking(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pyarrow")
    import test_golongrl_end_to_end as golong
    from transformers import AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    import memagent_decode_probe as probe
    import rl_rollout as rr

    config = golong._config(tmp_path, "sw", tmp_path / "start")
    # a multi-turn row (MRCR's shape): a long history and a short last user turn; the longest context, so chosen
    pool = Path(rr.rl_settings(__import__("yaml").safe_load(config.read_text()))["pool"])
    rows = rr._read_jsonl(pool)
    history = rows[0]["messages"][-1]["content"]
    rows[0]["messages"] = [{"role": "user", "content": history}, {"role": "assistant", "content": "Noted: " + history},
                           {"role": "user", "content": "Which code?"}]
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    engine = Scripted()
    monkeypatch.setattr(probe, "make_engine", lambda model, args, rl: engine)
    out = tmp_path / "probe.jsonl"
    assert probe.main(["--config", str(config), "--out", str(out), "--prompts", "3", "--samples", "2", "--window", "6",
                       "--chunk", "64", "--problem", "32", "--memory", "8", "--turn-max-tokens", "40"]) == 0
    printed = capsys.readouterr().out
    records = rr._read_jsonl(out)
    assert len(records) == 3 and all(len(r["samples"]) == 2 for r in records)
    tokenizer = AutoTokenizer.from_pretrained(golong.TOKENIZER)
    for r in records:
        assert r["chunks"] == math.ceil(r["prompt_tokens"] / 64) >= 2
        for s in r["samples"]:
            # a memory turn per chunk, then the final turn
            assert len(s["turns"]) == r["chunks"] + 1 and s["turns"][-1]["output"] == 9
            assert "\\boxed{seven}" in s["text"]
            for t in s["turns"][:-1]:
                assert t["closed"] == (t["finish"] == "stop") and (not t["closed"] or 0 < t["memory"] <= 8)
            value, _ = rr.golongrl_reward(s, r)
            assert 0.0 <= value <= 1.0
    memory_prompts = [p for p, b in engine.calls if "Updated memory:" in p]
    finals = [(p, b) for p, b in engine.calls if "Updated memory:" not in p]
    assert len(finals) == 6 and all(b == 24 for _, b in finals)  # the config's rl.max_tokens
    assert all(b == 40 for p, b in engine.calls if "Updated memory:" in p)
    # the first turn starts from no memory; a later turn carries the clipped memory of the last closed turn
    assert "No previous memory" in memory_prompts[0]
    carried = [re.search(r"<memory>\n(.*?)\n</memory>", p, re.S).group(1) for p in memory_prompts + [p for p, _ in finals]]
    for memory in carried:
        assert memory == "No previous memory" or len(tokenizer.encode(memory, add_special_tokens=False)) <= 8
    # the thinking model's chat template, the final turn without a section
    assert all("<|im_start|>assistant" in p for p, _ in engine.calls)
    # every turn is one user message: a multi-turn row's history reaches a turn only through its chunks
    assert all(p.count("<|im_start|>user") == 1 and "<|im_start|>assistant\nNoted" not in p for p, _ in engine.calls)
    multi = [r for r in records if r["id"] == rows[0]["id"]]  # the history, the reply and the question read in chunks
    assert len(multi) == 1 and multi[0]["prompt_tokens"] > 2 * len(tokenizer.encode(history, add_special_tokens=False))
    # the final turn asks for a box on the maths rows alone: the others answer in their problem's own format
    assert all("<section>" not in p and "Your answer:" in p for p, _ in finals)
    maths = sum("math" in r["source"] for r in records)
    assert sum("put the answer in \\boxed{}" in p for p, _ in finals) == 2 * maths
    assert re.search(r"MEMAGENT TOTAL 6 samples, \d+ turns", printed)
    assert re.search(r"MEMAGENT THROUGHPUT \d+ generated tokens per second over the probe; \d+ over the middle half", printed)
    # the window: the tiny pool's rows (fewer than --window), rl.samples_per_prompt samples each
    assert re.search(r"MEMAGENT ESTIMATE per update \(\d prompts x 4 samples\): \d+ turns, [0-9.]+M generated", printed)
    assert "MEMAGENT DONE" in printed and json.loads(out.read_text().splitlines()[0])["id"]


def test_throughput_spreads_a_turns_tokens_over_its_span_and_counts_the_turns_in_flight():
    import memagent_decode_probe as probe

    # two turns over [0, 10] of 100 tokens each, a third over [5, 15] of 200
    spans = [(0.0, 10.0, 100), (0.0, 10.0, 100), (5.0, 15.0, 200)]
    assert probe.throughput(spans, 0.0, 15.0) == pytest.approx((400 / 15, 30 / 15))
    assert probe.throughput(spans, 5.0, 10.0) == pytest.approx((40.0, 3.0))  # 10 + 10 + 20 tokens per second
    assert probe.throughput(spans, 12.0, 14.0) == pytest.approx((20.0, 1.0))


def test_the_final_turn_asks_for_a_box_on_the_maths_rows_alone():
    import test_golongrl_end_to_end as golong
    from transformers import AutoTokenizer
    from types import SimpleNamespace

    try:
        tokenizer = AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    import memagent_decode_probe as probe

    args = SimpleNamespace(problem=32, chunk=64, memory=8, turn_max_tokens=40, final_max_tokens=24, memory_thinking="on")
    finals = {}
    for source in ("math_longcot_math_verify", "EM", "longbench_pro", "multitableqa_pretraining", "selection"):
        row = {"source": source, "messages": [{"role": "user", "content": "Which code? Answer with [Answer] X."}]}
        c = probe.Conversation(0, row, tokenizer, args, {"enable_thinking": True})
        c.step = c.chunks  # past its memory turns
        finals[source], budget = c.next_turn()
        assert budget == 24 and "Which code? Answer with [Answer] X." in finals[source] and "<memory>" in finals[source]
    assert "put the answer in \\boxed{}" in finals.pop("math_longcot_math_verify")
    assert all("boxed" not in text and "based on the previous memory." in text for text in finals.values())


def test_memory_thinking_off_starts_the_memory_after_an_empty_thinking_block():
    """--memory-thinking off: a memory turn's prompt ends in Qwen3's empty thinking block and its whole
    output is the memory; the final turn's thinking stays open."""
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    import test_golongrl_end_to_end as golong
    try:
        tokenizer = AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    import memagent_decode_probe as probe

    args = SimpleNamespace(problem=32, chunk=64, memory=8, turn_max_tokens=40, final_max_tokens=24, memory_thinking="off")
    row = {"source": "EM", "messages": [{"role": "user", "content": "word " * 40 + "What is the code?"}]}
    c = probe.Conversation(0, row, tokenizer, args, {})
    assert c.chunks == 1
    text, budget = c.next_turn()
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and budget == 40
    c.take({"text": "the code is seven", "output_tokens": 5, "input_tokens": 90, "finish": "stop"})
    assert c.memory == "the code is seven" and c.turns[0]["closed"] and c.turns[0]["memory"] == 4
    text, budget = c.next_turn()
    assert text.endswith("<|im_start|>assistant\n<think>\n") and "the code is seven" in text and budget == 24

