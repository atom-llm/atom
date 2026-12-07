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
"""The judged scores of the GoLongRL tasks (atom/eval/golong.py) on the responses their rows store.

Judge calls, parsing and arithmetic are theirs: DocMath = max(rule, judge) per item (evalscope's
max_acc), FRAMES = max(CEM, judge) per item (score_frame.py; the judge-only number, evalscope's acc,
is kept beside it), CorpusQA = judge, LongBench v1 QA = the judge's best over the gold answers,
averaged per subset, then over subsets. The judge model is the substitution: a Gemini model
(DEFAULT_MODEL) through Gemini's OpenAI-compatible endpoint, instead of their deepseek-chat; any
OpenAI-compatible endpoint can be named. Temperature 0 as theirs; every call carries an output
budget of MAX_OUTPUT_TOKENS instead of their 4096 / none, since a thinking judge spends that
budget on its trace before the verdict. The model, endpoint and every reply are
recorded. Replies are cached on disk keyed by (model, messages, parameters).

A call that keeps failing after the retries, or a reply cut at the output budget, is left unjudged
(counted in `failed`), never scored 0: rerun to fill it. No GPU is needed; the key is read from
JUDGE_API_KEY, else GEMINI_API_KEY, or --api-key-file:

    GEMINI_API_KEY=... python -m atom.eval.golong_judge --results-dir <rows> --data-root <golong data>
"""

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atom.eval import golong

DEFAULT_MODEL = "gemini-3.8-flash"
# thinking tokens count against this budget on Gemini's thinking models
MAX_OUTPUT_TOKENS = 16384

JUDGED = ("golong_docmath", "golong_frames", "golong_corpusqa", "golong_lbv1qa")
# theirs: evalscope's LLMJudge T 0 / max_tokens 4096 (DocMath, FRAMES), their scripts T 0 and no
# max_tokens (CorpusQA, LongBench v1); the budget covers a thinking trace
EVALSCOPE_PARAMS = SCRIPT_PARAMS = {"temperature": 0.0, "max_tokens": MAX_OUTPUT_TOKENS}
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class Judge:
    def __init__(self, model, base_url, api_key, cache_path=None, retries=6, timeout=600.0):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.retries, self.timeout = retries, timeout
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache, self.calls, self._lock = {}, 0, threading.Lock()
        if self.cache_path and self.cache_path.exists():
            for line in open(self.cache_path):
                row = json.loads(line)
                self.cache[row["key"]] = row["text"]

    def key(self, messages, params, attempt=0):
        blob = json.dumps([self.model, messages, params, attempt], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, messages, params, attempt=0):
        """The reply text, or None when the endpoint keeps failing. `attempt` > 0 is a fresh call
        (their LongBench v1 retry of an unparsable reply)."""
        key = self.key(messages, params, attempt)
        if key in self.cache:
            return self.cache[key]
        text = self.request(messages, params)
        if text is not None:
            with self._lock:
                self.cache[key] = text
                if self.cache_path:
                    with open(self.cache_path, "a") as f:
                        f.write(json.dumps({"key": key, "model": self.model, "text": text}, ensure_ascii=False) + "\n")
        return text

    def request(self, messages, params):
        import requests

        if not self.api_key:
            raise SystemExit("no judge key: set JUDGE_API_KEY or pass --api-key-file")
        body = {"model": self.model, "messages": messages, **params}
        delay = 5.0
        for attempt in range(self.retries):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
                with self._lock:
                    self.calls += 1
                if resp.status_code == 200:
                    choice = resp.json()["choices"][0]
                    if choice.get("finish_reason") == "length":  # verdict cut at the budget: unjudged
                        print("judge: reply cut at the output budget")
                        return None
                    return choice["message"]["content"] or ""
                print(f"judge: HTTP {resp.status_code} {resp.text[:200]}")
            except Exception as e:  # network errors: retried like a 5xx
                print(f"judge: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
        return None


def _frames_prompts(root: Path) -> list:
    return [golong.DOC_TEMPLATE.format(context=golong.frames_context(r), question=r["Prompt"])
            for r in golong._jsonl(root / "frames/test.jsonl")]


def judge_item(task, p, judge, frames_prompts=None):
    """(score, judge record) of one prediction, or (None, record) when a call failed."""
    response = p["response"]
    if task == "golong_docmath":
        pred = golong.docmath_prediction(response)
        reply = judge(golong.orm_messages(p["question"], p["gold"]["answer"], pred), EVALSCOPE_PARAMS)
        if reply is None:
            return None, {"pred": pred}
        llm = golong.orm_correct(reply)
        return max(p["score"], llm), {"pred": pred, "llm": llm, "reply": reply}
    if task == "golong_frames":
        pred = golong.frames_prediction(response)
        problem = f"**User**: {frames_prompts[p['id']]}"  # evalscope's input_text of the one user turn
        reply = judge(golong.orm_messages(problem, p["gold"], pred), EVALSCOPE_PARAMS)
        if reply is None:
            return None, {"pred": pred}
        llm = golong.orm_correct(reply)
        return (1.0 if (p["score"] or llm >= 0.5) else 0.0), {"pred": pred, "llm": llm, "reply": reply}
    if task == "golong_corpusqa":
        pred = golong.corpusqa_prediction(response)
        reply = judge(golong.corpusqa_judge_messages(p["question"], pred, p["gold"]), SCRIPT_PARAMS)
        if reply is None:
            return None, {"pred": pred}
        return float(golong.corpusqa_judge_correct(reply)), {"pred": pred, "reply": reply}
    if task == "golong_lbv1qa":
        pred = golong.lbv1_prediction(response)
        per_answer, replies = [], []
        for answer in p["gold"]:
            score = 0.5
            for attempt in range(3):  # an unparsable reply is asked again, three times in all, then 0
                reply = judge(golong.lbv1_judge_messages(p["question"], pred, answer), SCRIPT_PARAMS, attempt)
                if reply is None:
                    return None, {"pred": pred}
                replies.append(reply)
                score = golong.lbv1_judge_score(reply)
                if score != 0.5:
                    break
            per_answer.append(0 if score == 0.5 else score)
        return (float(max(per_answer)) if per_answer else 0.0), {"pred": pred, "replies": replies}
    raise ValueError(task)


def judge_file(path: Path, judge: Judge, root: Path, threads: int, limit=None):
    record = json.load(open(path))
    task = record["overall"]["task"]
    preds = record["predictions"]
    frames_prompts = _frames_prompts(root) if task == "golong_frames" else None
    todo = [p for p in preds if (p.get("judge") or {}).get("model") != judge.model][:limit]

    def run(p):
        score, rec = judge_item(task, p, judge, frames_prompts)
        if score is not None:
            p["judge"] = {"model": judge.model, "score": score, **rec}

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, todo))
    judged = [p for p in preds if (p.get("judge") or {}).get("model") == judge.model]
    summary = {"model": judge.model, "base_url": judge.base_url, "total": len(preds), "judged": len(judged),
               "failed": len(preds) - len(judged)}
    if len(judged) == len(preds):
        summary.update(golong.aggregate(task, preds, [p["judge"]["score"] for p in preds]))
        if task in ("golong_docmath", "golong_frames"):  # the judge-only number (evalscope's llm acc)
            summary["judge_only"] = golong.aggregate(task, preds, [p["judge"]["llm"] for p in preds])["score"]
    record["overall"]["golong_judge"] = summary
    tmp = path.with_suffix(path.suffix + ".tmp")
    json.dump(record, open(tmp, "w"), indent=2)
    os.replace(tmp, path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--data-root", type=Path, default=golong.data_root(), help="GOLONG_DATA (FRAMES prompts)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=GEMINI_OPENAI_URL)
    parser.add_argument("--api-key-file", default=None, help="else JUDGE_API_KEY, else GEMINI_API_KEY")
    parser.add_argument("--cache", type=Path, default=None, help="default <results-dir>/.golong_judge_cache.jsonl")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="judge at most N predictions per row (smoke)")
    args = parser.parse_args(argv)
    files = [Path(f) for f in args.files]
    if args.results_dir:
        files += sorted(p for p in args.results_dir.glob("*.json") if any(f".{t}." in p.name for t in JUDGED))
    if not files:
        raise SystemExit("no judged GoLongRL rows found")
    key = (open(args.api_key_file).read().strip() if args.api_key_file
           else os.environ.get("JUDGE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    cache = args.cache or ((args.results_dir or files[0].parent) / ".golong_judge_cache.jsonl")
    judge = Judge(args.model, args.base_url, key, cache)
    for path in files:
        s = judge_file(path, judge, args.data_root, args.threads, args.limit)
        print(f"{path.name}: judged {s['judged']}/{s['total']} failed {s['failed']} score {s.get('score')} "
              f"judge_only {s.get('judge_only')}")
    print(f"GOLONG JUDGE DONE model={judge.model} api_calls={judge.calls}")


if __name__ == "__main__":
    main()
