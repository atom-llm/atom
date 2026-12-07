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
"""GoLongRL's evaluation protocol (atom/eval/golong.py, golong_judge.py): the scorers return what their
code returns on frozen cases (expected values computed by their scripts and evalscope adapters), the
loaders build their prompts and truncations, and the judge applies their per-task arithmetic."""
import json
import zipfile
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from atom.eval import golong, golong_judge

# (response, answer, prefix, their mrcr_eval.grade(strip_thinking(response.strip())))
MRCR = [("tr</think>\n\nAB12hello world", "AB12hello world", "AB12", 1.0), ("tr</think>x</think>AB12hello", "AB12hello world", "AB12", 0.0),
        ("tr</think>\n\nAB12hello", "AB12hello world", "AB12", 0.625), ("no trace AB12hello", "AB12hello", "AB12", 0.0),
        ("<think>a</think>AB12hello world", "AB12hello world", "AB12", 1.0), ("  tr</think>  AB12hello world  ", "AB12hello world", "AB12", 1.0)]
# (response, ground truth, answer type, evalscope's DocMath rule acc under remove_until </think>)
DOCMATH = [("t</think>Therefore, the answer is 1,234.5.", "1234.5", "float", 1), ("t</think>Therefore, the answer is 12.3%", "0.123", "float", 1),
           ("t</think>so the value is 5", "0.0", "float", 1), ("t</think>Therefore, the answer is True", "True", "bool", 1),
           ("t</think>Therefore, the answer is False", "False", "bool", 0), ("t Therefore, the answer is 42", "42", "int", 1),
           ("", "3", "int", 0), ("t</think>Therefore, the answer is $1.2 million", "1200000", "float", 1),
           ("t</think>Therefore, the answer is 1.2 x 10^3", "1200", "float", 1), ("<think>x</think>  the answer is (-7)", "-7", "int", 1)]
# (response, target, score_frame.py CEM, evalscope's FRAMES extracted answer)
FRAMES = [("t</think>The answer is Jane Ballou.", "Jane Ballou", True, ""), ("t</think>Therefore, the answer is **Jane**.", "Jane Ballou", False, "Jane"),
          ("Jane Ballou appears in the trace only", "Jane Ballou", True, ""), ("t</think>1,000 people", "1000", True, "")]
# (response, gold, evalscope's LongBench-V2 acc: parse_answers on the full completion)
LBV2 = [("t\nANSWER: C\n</think>\nANSWER: B", "B", 0.0), ("<think>ANSWER: C</think>\nANSWER: B", "B", 1.0),
        ("t</think>The correct one is (B)", "B", 1.0), ("t</think>answer: b", "B", 0.0), ("t</think>ANSWER: A, B", "A", 0.0),
        # ours: the prompt's own bracketed form is an answer; its placeholder is none
        ("t</think>So **B**.\n\nANSWER: [B]", "B", 1.0), ("t</think>ANSWER: [LETTER]", "B", 0.0)]
LBV1 = [('t</think>Therefore, the answer is "Paris".', 'Paris"'), ("t</think>\nfirst line\nlast line.", "last line"),
        ("no close (Rome)", "no close (Rome)")]
CORPUSQA = [("t</think>\nThe answer is: 282\nExplanation", "282"), ("t</think>x</think>the answer is 3", "3"), ("no close", "no close")]


@pytest.mark.parametrize("response, answer, prefix, expected", MRCR)
def test_mrcr_score_is_theirs(response, answer, prefix, expected):
    assert golong.mrcr_score(response, {"answer": answer, "prefix": prefix}) == expected


@pytest.mark.parametrize("response, gt, kind, expected", DOCMATH)
def test_docmath_rule_is_theirs(response, gt, kind, expected):
    assert golong.docmath_rule_acc(golong.docmath_prediction(response), gt, kind) == expected


@pytest.mark.parametrize("response, target, cem, extracted", FRAMES)
def test_frames_cem_and_extraction_are_theirs(response, target, cem, extracted):
    assert golong.frames_cem(response, target) is cem
    assert golong.frames_prediction(response) == extracted


@pytest.mark.parametrize("response, gold, expected", LBV2)
def test_lbv2_score_is_theirs(response, gold, expected):
    assert golong.lbv2_score(response, gold) == expected


@pytest.mark.parametrize("response, expected", LBV1)
def test_lbv1_extraction_is_theirs(response, expected):
    assert golong.lbv1_prediction(response) == expected


@pytest.mark.parametrize("response, expected", CORPUSQA)
def test_corpusqa_extraction_is_theirs(response, expected):
    assert golong.corpusqa_prediction(response) == expected


def test_judge_reply_parsers_are_theirs():
    assert [golong.lbv1_judge_score(x) for x in ("[[ Yes ]]", "nothing", "[[no]] and [[yes]]")] == [1, 0.5, 0]
    assert [golong.corpusqa_judge_correct(x) for x in ("ok [[YES]]", "[[YES]] [[NO]]", "yes")] == [True, False, False]
    assert [golong.orm_correct(x) for x in ("[[NO]] YES", "yes", "[[YES]]")] == [1.0, 0.0, 1.0]


# --------------------------------------------------------------------------- loaders
CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}")


def word_tokenizer(path=None):
    vocab = {"<pad>": 0, "<eos>": 1, **{f"w{i}": i + 2 for i in range(30)}}
    tok = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<pad>")
    fast.chat_template = CHAT
    if path is not None:
        fast.save_pretrained(path)
    return fast


def words(n, start=0):
    return " ".join(f"w{(start + i) % 30}" for i in range(n))


def data_root(path: Path) -> Path:
    """Every source in the module's layout, with a few records in each real format."""
    def jl(rel, rows):
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text("".join(json.dumps(r) + "\n" for r in rows))

    mrcr = [{"id": f"2needle_{i}", "needle_count": 2, "bin": "4096-8192", "random_string_to_prepend": "w1",
             "answer": f"w1 {words(4, i)}", "prompt": [{"role": "user", "content": words(20, i)},
                                                     {"role": "assistant", "content": words(10, i + 3)},
                                                     {"role": "user", "content": words(5, i + 7)}]} for i in range(3)]
    for name in ("mrcr_0_128K", "mrcr_128K_512K", "mrcr_512K_1M"):
        jl(f"mrcr/{name}.jsonl", mrcr)
    for s in golong.DOCMATH_SUBSETS:
        jl(f"docmath/default_{s}.jsonl", [{"question_id": f"{s}-{i}", "question": words(6, i), "ground_truth": 12.5 + i,
                                            "paragraphs": [words(30, i), words(10, i + 1)]} for i in range(2)])
    jl("frames/test.jsonl", [{"Prompt": words(8, i), "Answer": "w3 w4", "wiki_items": [
        {"title": "w5", "text": words(25, i)}, {"title": "w6", "text": words(15, i)}]} for i in range(3)])
    jl("corpusqa/128k_4domains.jsonl", [{"id": f"education_en_{i}", "question": words(5, i), "answer": [1.0, "w2"],
                                         "prompt": [{"role": "system", "content": "w9"},
                                                    {"role": "user", "content": words(40, i)}]} for i in range(3)])
    (path / "lbv2").mkdir(parents=True, exist_ok=True)
    (path / "lbv2/data.json").write_text(json.dumps([
        {"_id": f"lb{i}", "length": "short", "difficulty": "easy", "context": words(50, i), "question": words(5, i),
         "choice_A": "w1", "choice_B": "w2", "choice_C": "w3", "choice_D": "w4", "answer": "B"} for i in range(3)]))
    (path / "lbv1").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path / "lbv1/data.zip", "w") as z:
        for s in golong.LBV1_SUBSETS:
            z.writestr(f"data/{s}.jsonl", "".join(json.dumps(
                {"input": words(4, i), "context": words(30, i), "answers": ["w2", "w3 w4"]}) + "\n" for i in range(2)))
    return path


def test_loaders_build_their_prompts(tmp_path):
    tok, root = word_tokenizer(), data_root(tmp_path)
    for task in golong.SPECS:
        items, _, defaults = golong.load_golong_task(task, tok, root)
        assert items and all(it["text"].endswith("<|im_start|>assistant\n<think>\n") for it in items), task
        assert (defaults["max_new_tokens"], defaults["temperature"], defaults["top_p"]) == (51200, 0.7, 0.95)
        assert defaults["horizon"] == golong.SPECS[task][0] and defaults["judged"] == golong.SPECS[task][2]
    lbv1, _, _ = golong.load_golong_task("golong_lbv1qa", tok, root)
    assert [it["meta"]["id"] for it in lbv1[:2]] == ["narrativeqa_0", "narrativeqa_1"] and len(lbv1) == 10
    assert lbv1[0]["text"] == tok.apply_chat_template([{"role": "user", "content": golong.LBV1_TEMPLATE.format(
        context=words(30, 0), question=words(4, 0))}], tokenize=False, add_generation_prompt=True)
    cq, _, _ = golong.load_golong_task("golong_corpusqa", tok, root)
    assert cq[0]["text"].startswith("<|im_start|>system\nw9<|im_end|>\n")
    lb2, _, _ = golong.load_golong_task("golong_lbv2", tok, root)
    assert "A) w1\nB) w2\nC) w3\nD) w4" in lb2[0]["text"] and "one of A,B,C,D." in lb2[0]["text"]
    doc, _, _ = golong.load_golong_task("golong_docmath", tok, root)
    assert doc[0]["gold"] == {"answer": "12.5", "type": "float"} and doc[0]["meta"]["subset"] == "complong_testmini"


def test_mrcr_cut_joins_the_history_and_keeps_the_query(tmp_path, monkeypatch):
    """Over the cap: every message but the last joined by newlines into one user turn, cut in its middle
    to cap - query - 1024 tokens; under it: the conversation as it is."""
    tok, root = word_tokenizer(), data_root(tmp_path)
    record = json.loads((root / "mrcr/mrcr_0_128K.jsonl").read_text().splitlines()[0])
    record["prompt"][0]["content"] = words(1200)
    (root / "mrcr/mrcr_0_128K.jsonl").write_text(json.dumps(record) + "\n")
    # budget = cap - 5 query tokens - 1024 = 12: the first 6 and the last 6 history tokens
    monkeypatch.setitem(golong.MRCR_MAX_INPUT_TOKENS, "golong_mrcr", 1024 + 5 + 12)
    items, _, _ = golong.load_golong_task("golong_mrcr", tok, root)
    cut = " ".join(words(1200).split()[:6] + words(10, 3).split()[-6:])
    assert items[0]["text"] == tok.apply_chat_template([{"role": "user", "content": cut}, {"role": "user", "content": words(5, 7)}],
                                                       tokenize=False, add_generation_prompt=True)
    monkeypatch.setitem(golong.MRCR_MAX_INPUT_TOKENS, "golong_mrcr", 131072)
    items, _, _ = golong.load_golong_task("golong_mrcr", tok, root)
    assert "<|im_start|>assistant\n" + words(10, 3) in items[0]["text"]


def test_docmath_cut_keeps_head_and_tail_tokens():
    tok = word_tokenizer()
    assert golong.truncate_middle_tokens(words(20), 6, tok) == " ".join(words(20).split()[:3] + words(20).split()[-3:])
    assert golong.truncate_middle_tokens(words(5), 6, tok) == words(5)


def test_aggregate_lbv1_averages_subsets_others_items():
    preds = [{"subset": "a", "score": 1.0}, {"subset": "a", "score": 1.0}, {"subset": "a", "score": 0.0}, {"subset": "b", "score": 0.0}]
    assert golong.aggregate("golong_lbv1qa", preds)["score"] == round(100 * (2 / 3 + 0) / 2, 2)
    assert golong.aggregate("golong_docmath", preds)["score"] == 50.0
    assert golong.aggregate("golong_mrcr", [{"bin": "1-2", "score": 0.5}])["per_bin"] == {"1-2": 50.0}


# ------------------------------------------------------------------ judge
class FakeJudge:
    model, base_url, calls = "fake", "u", 0

    def __init__(self, replies):
        self.replies, self.sent = replies, []

    def __call__(self, messages, params, attempt=0):
        self.sent.append(messages)
        reply = self.replies(messages, attempt)
        return reply


def test_judge_applies_their_arithmetic(tmp_path):
    preds = [{"subset": "narrativeqa", "question": "q", "gold": ["a", "b"], "response": "t</think>Therefore, the answer is a", "score": 0},
             {"subset": "qasper", "question": "q", "gold": ["c"], "response": "t</think>Therefore, the answer is z", "score": 0}]
    row = tmp_path / "x.golong_lbv1qa.dense.seed0.json"
    row.write_text(json.dumps({"overall": {"task": "golong_lbv1qa"}, "predictions": preds}))
    # answer "a" judged YES, answer "b" unparsable three times (scored 0), "c" NO
    judge = FakeJudge(lambda m, k: "[[YES]]" if "Answer 2: a" in m[0]["content"] else ("x" if "Answer 2: b" in m[0]["content"] else "[[NO]]"))
    s = golong_judge.judge_file(row, judge, tmp_path, threads=1)
    assert s["score"] == 50.0 and s["per_subset"] == {"narrativeqa": 100.0, "qasper": 0.0} and s["failed"] == 0
    assert len(judge.sent) == 1 + 3 + 1
    doc = [{"subset": "complong_testmini", "question": "q", "gold": {"answer": "5", "type": "int"}, "score": 1.0,
            "response": "t</think>Therefore, the answer is 5"},
           {"subset": "complong_testmini", "question": "q", "gold": {"answer": "5", "type": "int"}, "score": 0.0,
            "response": "t</think>Therefore, the answer is five"}]
    row = tmp_path / "x.golong_docmath.dense.seed0.json"
    row.write_text(json.dumps({"overall": {"task": "golong_docmath"}, "predictions": doc}))
    s = golong_judge.judge_file(row, FakeJudge(lambda m, k: "[[NO]]" if "Answer 2: 5" in m[1]["content"] else "[[YES]]"),
                                tmp_path, threads=2)
    assert s["score"] == 100.0 and s["judge_only"] == 50.0
    failing = FakeJudge(lambda m, k: None)
    row.write_text(json.dumps({"overall": {"task": "golong_docmath"}, "predictions": doc}))
    s = golong_judge.judge_file(row, failing, tmp_path, threads=1)
    assert s["failed"] == 2 and "score" not in s


def test_judge_requests_gemini_and_leaves_a_cut_verdict_unjudged(tmp_path, monkeypatch):
    import requests

    sent, replies = [], [{"finish_reason": "length", "message": {"content": "partial"}},
                         {"finish_reason": "stop", "message": {"content": "[[YES]]"}}]

    class Resp:
        status_code = 200

        def __init__(self, choice):
            self.choice = choice

        def json(self):
            return {"choices": [self.choice]}

    def post(url, json, timeout, headers):
        sent.append((url, json, headers))
        return Resp(replies[len(sent) - 1])

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    preds = [{"subset": "complong_testmini", "question": "q", "gold": {"answer": "5", "type": "int"}, "score": 0.0,
              "response": "t</think>Therefore, the answer is five"}]
    row = tmp_path / "x.golong_docmath.dense.seed0.json"
    row.write_text(json.dumps({"overall": {"task": "golong_docmath"}, "predictions": preds}))
    golong_judge.main(["--files", str(row), "--data-root", str(tmp_path), "--threads", "1"])
    url, body, headers = sent[0]
    assert url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert body["model"] == "gemini-3.8-flash" and body["temperature"] == 0.0 and body["max_tokens"] == 16384
    assert headers == {"Authorization": "Bearer k"} and len(sent) == 1  # a cut verdict is not retried
    assert json.loads(row.read_text())["overall"]["golong_judge"]["failed"] == 1
    golong_judge.main(["--files", str(row), "--data-root", str(tmp_path), "--threads", "1"])
    assert json.loads(row.read_text())["overall"]["golong_judge"]["score"] == 100.0
