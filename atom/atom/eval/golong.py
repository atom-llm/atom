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
"""GoLongRL's long-context evaluation (arXiv 2605.19577; it follows QwenLong-L1.5's protocol): the tasks,
their prompts and their scorers; atom/eval/golong_sglang.py runs them.

Ported from github.com/xiaoxuanNLP/GoLongRL (Eval/QwenLong-Benchmarks/evalscope, an evalscope fork):
mrcr_eval.py, lbv1qa_eval.py, corpusqa_eval.py, score_frame.py and the fork's docmath, frames and
longbench_v2 adapters. Prompts, truncation, sampling, answer extraction and the rule scores are
theirs; the judged scores come from atom/eval/golong_judge.py on the stored responses.
atom/eval/EVAL_GUIDE.md lists the points where their code leaves a choice open and
what this port does at each.

    golong_docmath          DocMath-Eval testmini, 4 subsets (800)   max(rule, judge), item mean
    golong_lbv2             LongBench-V2 (503)                        first "ANSWER: X", item mean
    golong_frames           FRAMES (824)                              judge (and CEM), item mean
    golong_mrcr             MRCR <= 128K (1500)                       SequenceMatcher ratio, item mean
    golong_corpusqa         CorpusQA 128k (329)                       judge, item mean
    golong_lbv1qa           LongBench v1 QA, 5 subsets (1000)         judge, mean of subset means
    golong_mrcr_128k_512k   MRCR 128K-512K, YaRN 2 over 262144        SequenceMatcher ratio
    golong_mrcr_512k_1m     MRCR 512K-1M, YaRN 4 over 262144          SequenceMatcher ratio

Every task: the chat template as their vLLM server renders it, sampling T 0.7 / top-p 0.95 (top-k
from the model's generation_config, vLLM's default), 51200 new tokens within the server's
max-model-len (the horizon). Data: python -m atom.eval.golong --prepare <root> (GOLONG_DATA).
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import string
import unicodedata
import zipfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

MAX_NEW_TOKENS = 51200
TEMPERATURE = 0.7
TOP_P = 0.95
# vLLM --max-model-len of each script; the long MRCR bins extend RoPE with YaRN over the native 262144
HORIZON = 182272


def _yarn(factor):
    return {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": 262144}


# task -> (horizon, rope_scaling, judged)
SPECS = {
    "golong_docmath": (HORIZON, None, True),
    "golong_lbv2": (HORIZON, None, False),
    "golong_frames": (HORIZON, None, True),
    "golong_mrcr": (HORIZON, None, False),
    "golong_corpusqa": (HORIZON, None, True),
    "golong_lbv1qa": (HORIZON, None, True),
    "golong_mrcr_128k_512k": (524288, _yarn(2.0), False),
    "golong_mrcr_512k_1m": (1048576, _yarn(4.0), False),
}
# mrcr_eval.py --max_input_tokens of each MRCR script
MRCR_MAX_INPUT_TOKENS = {"golong_mrcr": 131072, "golong_mrcr_128k_512k": 524288, "golong_mrcr_512k_1m": 1048576}

_GE = "https://huggingface.co/datasets/Kwai-Klear/GoLongRL-Eval/resolve/d0d5217a656fdf59eab98c3bcfb33d8b57cb0259/datasets"
# local path -> (url, bytes, sha256); every file is checked after download
SOURCES = {
    "mrcr/mrcr_0_128K.jsonl": (f"{_GE}/mrcr/mrcr_0_128K.jsonl", 287879055,
                               "783a5c3f4ee35f2f367f1d902787226bb6ab248ce7b7565a5bd4155e7f14d590"),
    "mrcr/mrcr_128K_512K.jsonl": (f"{_GE}/mrcr/mrcr_128K_512K.jsonl", 759232853,
                                  "ef12f560cff5dfca65546071da4ecedff927dfc0486ac21eb2e252879fed6139"),
    "mrcr/mrcr_512K_1M.jsonl": (f"{_GE}/mrcr/mrcr_512K_1M.jsonl", 1141758650,
                                "a0f73de4d77588cf6c8fdc77d4176b9d155ac469df1474ceed9b59a2d1f82fbc"),
    **{f"docmath/default_{s}_testmini.jsonl": (f"{_GE}/docmath/default_{s}_testmini.jsonl", n, h) for s, n, h in (
        ("complong", 53789524, "bdfcda9ae332568cdad6ed1e3c94acf8c311ad67829c41064cd19e449d5ebb6f"),
        ("compshort", 479416, "d769be3e820b7e0039665c64142d0dd799519f6e1fbc2f0570a862c39f60e2d6"),
        ("simplong", 1470877, "0d3d1fcb4f579556e8f7f35138b035a955b8fc5244bda65fadb1dbbc48736409"),
        ("simpshort", 707008, "475b28017cf813e536018cee7c6e380296fcfdc5cd6ac7882cf43461c8222418"))},
    "frames/test.jsonl": ("https://www.modelscope.cn/api/v1/datasets/iic/frames/repo?"
                          "Revision=f75b483d564170e3860cdfc627aed186c703613b&FilePath=test.jsonl",
                          57505625, "5db1799137d8616aa48a7e4de6f7a2abb9b2064a39cedfe4371747951977c5ec"),
    # byte-identical to ModelScope ZhipuAI/LongBench-v2 data.json, evalscope's source (same sha256)
    "lbv2/data.json": ("https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/"
                       "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json", 465490535,
                       "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"),
    "corpusqa/128k_4domains.jsonl": ("https://huggingface.co/datasets/Tongyi-Zhiwen/CorpusQA/resolve/"
                                     "272dee3575d2b84e17890483253b92a08a39c87e/128k_4domains.jsonl", 108826451,
                                     "227fa5d6b0011d0e4e63ac27587421b13f500f73b9d468083ca9a323f5608ef6"),
    # THUDM/LongBench (renamed zai-org): the archive its loading script reads
    "lbv1/data.zip": ("https://huggingface.co/datasets/zai-org/LongBench/resolve/"
                      "5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip", 113932529,
                      "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"),
}
TASK_SOURCES = {
    "golong_docmath": [k for k in SOURCES if k.startswith("docmath/")],
    "golong_lbv2": ["lbv2/data.json"],
    "golong_frames": ["frames/test.jsonl"],
    "golong_mrcr": ["mrcr/mrcr_0_128K.jsonl"],
    "golong_corpusqa": ["corpusqa/128k_4domains.jsonl"],
    "golong_lbv1qa": ["lbv1/data.zip"],
    "golong_mrcr_128k_512k": ["mrcr/mrcr_128K_512K.jsonl"],
    "golong_mrcr_512k_1m": ["mrcr/mrcr_512K_1M.jsonl"],
}


def golong_task_names() -> tuple:
    return tuple(SPECS)


def is_golong_task(task: str) -> bool:
    return task in SPECS


def data_root() -> Path:
    return Path(os.environ.get("GOLONG_DATA", "/workspace/golong-data"))


def render(tokenizer, messages) -> str:
    """The prompt their vLLM chat endpoint builds: the model's template, generation prompt on,
    no template kwargs (Qwen3-2507 Thinking always opens the thought channel)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------- MRCR (mrcr_eval.py)
def mrcr_strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def mrcr_grade(response: str, answer: str, random_string_to_prepend: str) -> float:
    if not response.startswith(random_string_to_prepend):
        return 0.0
    response = response.removeprefix(random_string_to_prepend)
    answer = answer.removeprefix(random_string_to_prepend)
    return float(SequenceMatcher(None, response, answer).ratio())


def mrcr_truncate(messages, max_tokens: int, tok):
    """Over max_tokens (chat-template tokens), every message but the last is joined with newlines
    into one user message and cut in its middle to max_tokens - query - 1024 tokens."""
    if max_tokens <= 0:
        return messages
    total = len(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False))
    if total <= max_tokens or not messages:
        return messages
    query = messages[-1]
    query_tokens = len(tok.encode(query.get("content", ""), add_special_tokens=False))
    budget = max_tokens - query_tokens - 1024
    if budget <= 0:
        return [query]
    prefix_text = "\n".join(m.get("content", "") for m in messages[:-1])
    prefix_tokens = tok.encode(prefix_text, add_special_tokens=False)
    if len(prefix_tokens) > budget:
        half = budget // 2
        prefix_tokens = prefix_tokens[:half] + prefix_tokens[-half:]
        prefix_text = tok.decode(prefix_tokens, skip_special_tokens=True)
    return [{"role": "user", "content": prefix_text}, query]


def mrcr_score(response: str, gold) -> float:
    return mrcr_grade(mrcr_strip_thinking(response.strip()), gold["answer"], gold["prefix"])


# ------------------------------------------------- LongBench v1 QA (lbv1qa_eval.py)
LBV1_SUBSETS = ("narrativeqa", "qasper", "hotpotqa", "2wikimqa", "musique")
LBV1_TEMPLATE = """Please read the following text and answer the question below.
<text>
{context}
</text>
{question}
Format your response as follows: "Therefore, the answer is (insert answer here)"."""
LBV1_MAX_CONTEXT_CHARS = 500000


def lbv1_middle_truncate(text, max_chars):
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def strip_think_last(text):
    """lbv1qa_eval.py / corpusqa_eval.py strip_think: after the LAST close tag, else the whole text."""
    return text.split("</think>")[-1].strip() if "</think>" in text else text.strip()


def lbv1_extract_answer(text):
    def clean(s):
        s = s.strip().strip('"').strip("'").rstrip(".")
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1].strip()
        return s

    pattern = re.compile(r"[Tt]herefore,?\s*the answer is:?\s*(.+)", re.IGNORECASE)
    match = None
    for line in text.splitlines():
        m = pattern.search(line)
        if m:
            match = m
    if match:
        return clean(match.group(1))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return clean(lines[-1])
    return text.strip()


def _normalize_zh(s):
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("P", "Z", "C"))
    return s.lower()


def _normalize_en(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _lbv1_tokenize(text):
    if any("一" <= ch <= "鿿" for ch in text):
        return list(_normalize_zh(text))
    return _normalize_en(text).split()


def lbv1_f1(prediction, ground_truth):
    pred_tokens, gold_tokens = _lbv1_tokenize(prediction), _lbv1_tokenize(ground_truth)
    if not pred_tokens or not gold_tokens:
        return int(pred_tokens == gold_tokens)
    num_same = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if num_same == 0:
        return 0.0
    precision, recall = num_same / len(pred_tokens), num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def lbv1_prediction(response: str) -> str:
    """What their judge sees: the stored response is strip_think(content.strip())."""
    return lbv1_extract_answer(strip_think_last(response.strip()))


def lbv1_judge_messages(question, pred, answer):
    prompt = f'''You are an expert in verifying if two answers are the same.
Your input is a problem and two answers, Answer1 and Answer2. You need to check if they are equivalent.
Your task is to determine if two answers are equivalent, without attempting to solve the original problem.
Compare the answers to verify they represent identical values or meaning, even when written in different forms or notations.
Your output must follow the following format:
1) Provide an explanation for why the answers are equivalent or not.
2) Then provide your final answer in the form of: [[YES]] or [[NO]]
Problem: {question}
Answer 1: {pred}
Answer 2: {answer}'''
    return [{"role": "user", "content": prompt}]


def lbv1_judge_score(text: str) -> float:
    """1 / 0, or 0.5 when the reply has no [[YES]] / [[NO]] (their caller retries, then scores 0)."""
    match = re.search(r"\[\[\s*(yes|no)\s*\]\]", text, re.IGNORECASE)
    if not match:
        return 0.5
    return 1 if match.group(1).lower() == "yes" else 0


# ------------------------------------------------------------ CorpusQA (corpusqa_eval.py)
CORPUSQA_JUDGE_SYSTEM = """You are an expert in verifying if two answers are the same.
Your input is a problem and two answers, Answer 1 and Answer 2. You need to check if they are equivalent.
Your task is to determine if two answers are equivalent, without attempting to solve the original problem.
Compare the answers to verify they represent identical values or meaning, even when written in different forms or notations.

Your output must follow the following format:
1) Provide an explanation for why the answers are equivalent or not.
2) Then provide your final answer in the form of: [[YES]] or [[NO]]"""
CORPUSQA_JUDGE_USER = """
Problem: {problem}
Answer 1: {answer_1}
Answer 2: {answer_2}
"""


def corpusqa_extract_answer(text):
    m = re.search(r"[Tt]he answer is:?\s*(.*)", text)
    return m.group(1).strip() if m else text.strip()


def corpusqa_prediction(response: str) -> str:
    return corpusqa_extract_answer(strip_think_last(response.strip()))


def corpusqa_judge_messages(question, extracted, gold):
    return [{"role": "system", "content": CORPUSQA_JUDGE_SYSTEM},
            {"role": "user", "content": CORPUSQA_JUDGE_USER.format(problem=question, answer_1=extracted, answer_2=gold)}]


def corpusqa_judge_correct(content: str) -> bool:
    return "[[YES]]" in content and "[[NO]]" not in content


# ---------------------------------------- DocMath / FRAMES / LongBench-V2 (the evalscope fork)
DOC_TEMPLATE = """Please read the following text and answer the question below.

<text>
{context}
</text>

{question}

Format your response as follows: "Therefore, the answer is (insert answer here)"."""
DOCMATH_SUBSETS = ("complong_testmini", "compshort_testmini", "simplong_testmini", "simpshort_testmini")
DOCMATH_MAX_INPUT_TOKENS = 131000
# evalscope's GENERAL_ORM_PROMPT / ORM_USER_TEMPLATE (docmath/utils.py, frames/utils.py)
ORM_SYSTEM = """You are an expert in verifying if two answers are the same.
Your input is a problem and two answers, Answer 1 and Answer 2. You need to check if they are equivalent.
Your task is to determine if two answers are equivalent, without attempting to solve the original problem.
Compare the answers to verify they represent identical values or meaning, even when written in different forms or notations.

Your output must follow the following format:
1) Provide an explanation for why the answers are equivalent or not.
2) Then provide your final answer in the form of: [[YES]] or [[NO]]
"""
ORM_USER = """
Problem: {problem}
Answer 1: {answer_1}
Answer 2: {answer_2}
"""


def orm_messages(problem, reference, prediction):
    return [{"role": "system", "content": ORM_SYSTEM},
            {"role": "user", "content": ORM_USER.format(problem=problem, answer_1=reference, answer_2=prediction)}]


def orm_correct(reply: str) -> float:
    return 1.0 if "YES" in reply else 0.0


_THINK_BLOCK = re.compile(r'<think(?:\s+signature="([^"]*)")?(?:\s+redacted="(true)")?\s*>(.*?)</think>', re.DOTALL)


def evalscope_completion(text: str) -> str:
    """The completion evalscope scores: its assistant message takes the first <think>...</think>
    block out of the reply and strips the rest (a reply without an opening tag is unchanged)."""
    m = _THINK_BLOCK.search(text)
    return (text[:m.start()] + text[m.end():]).strip() if m else text


def remove_until(text: str, delimiter: str = "</think>") -> str:
    """evalscope's remove_until filter: the text after the FIRST delimiter, else all of it."""
    return text.split(delimiter, 1)[-1]


def truncate_middle_tokens(text: str, max_tokens: int, tok) -> str:
    tokens = tok.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    half = max_tokens // 2
    return tok.decode(tokens[:half] + tokens[-half:])


def docmath_extract_answer(response: str):
    response = response.replace("*", "").replace("(", "").replace(")", "")
    match = re.search(r"the answer is (\=?\≈?\`?\%?\$?\°?\£?\€?\¥?-?[0-9\.,]+)", response, re.IGNORECASE)
    if match:
        return match.group(1).replace(",", "").rstrip(".")
    return response


def _is_number(s):
    return bool(re.match(r"^[-+]?(\d{1,3}(,\d{3})*|(\d+))(\.\d+)?$", s))


def _docmath_normalize(prediction: str):
    import numpy as np
    from sympy import Rational

    prediction = prediction.strip()
    prediction = prediction.rstrip(".")
    for money in ["£", "€", "¥", "million", "billion", "thousand", "US", "USD", "RMB"]:
        prediction = prediction.replace(money, "")
    if "=" in prediction:
        prediction = prediction.split("=")[-1].strip()
    if "≈" in prediction:
        prediction = prediction.split("≈")[-1].strip()
    for ch in "`%$°":
        prediction = prediction.replace(ch, "")
    if prediction in ["true", "yes", "false", "no"]:
        prediction = "True" if prediction in ("true", "yes") else "False"
    if "True" in prediction or "False" in prediction:
        prediction = "True" if "True" in prediction else "False"
    if "approximately" in prediction:
        prediction = prediction.replace("approximately", "").strip()
    if " or " in prediction:
        prediction = prediction.split(" or ")[0]
    if re.match(r"[-+]?(?:[\d,]*\.*\d+) [^0-9 ]+$", prediction):
        prediction = re.search(r"([-+]?(?:[\d,]*\.*\d+)) [^0-9 ]+$", prediction).group(1)
    if re.match(r"[^0-9 ]+ [-+]?(?:[\d,]*\.*\d+)$", prediction):
        prediction = re.search(r"[^0-9 ]+ ([-+]?(?:[\d,]*\.*\d+))$", prediction).group(1)
    if re.match(r"[-+]?(?:[\d,]*\.*\d+)[^\d]{1,2}$", prediction):
        prediction = re.search(r"([-+]?(?:[\d,]*\.*\d+))[^\d]{1,2}$", prediction).group(1)
    if re.match(r"[^-+\d]{1,2}(?:[\d,]*\.*\d+)$", prediction):
        prediction = re.search(r"[^-+\d]{1,2}((?:[\d,]*\.*\d+))$", prediction).group(1)
    if "10^" in prediction:
        prediction = re.sub(r"10\^(-?\d+)", r"math.pow(10, \1)", prediction)
    if " x " in prediction:
        prediction = prediction.replace(" x ", "*")
    if " × " in prediction:
        prediction = prediction.replace(" × ", "*")
    if _is_number(prediction):
        prediction = prediction.replace(",", "")
    if "(a)" in prediction or "(b)" in prediction or "(c)" in prediction or "(d)" in prediction:
        prediction = '"' + re.search(r"\([a-d]\)", prediction).group(0) + '"'
    if not prediction:
        prediction = "0"
    try:
        # the extracted answer has no parentheses left (docmath_extract_answer drops them), so the
        # only calls this can make are the math.pow the 10^ rule writes in
        prediction = eval(prediction, {"math": math, "np": np, "Rational": Rational, "re": re})
    except Exception:
        prediction = 0
    if isinstance(prediction, (set, tuple)):
        prediction = list(prediction)
        if isinstance(prediction[0], complex):
            prediction = [tmp.real for tmp in prediction]
        elif isinstance(prediction[0], Rational):
            prediction = [float(tmp) for tmp in prediction]
    elif isinstance(prediction, np.ndarray):
        prediction = prediction.tolist()
    else:
        if isinstance(prediction, complex):
            prediction = prediction.real
        elif isinstance(prediction, Rational):
            prediction = float(prediction)
    return prediction


def _within_eps(pred, gt):
    eps = abs(gt) * 0.0015
    return gt - eps <= pred <= gt + eps


def _compare_two_numbers(p, gt):
    if isinstance(p, (int, float)):
        pass
    elif isinstance(p, (list, bool, str, tuple, complex, dict)):
        return False
    else:
        raise ValueError(p)
    v1, v2 = max(abs(gt), abs(p)), min(abs(gt), abs(p))
    if (v1 != 0 and v2 != 0) and int(math.log10(v1 / v2)) == math.log10(v1 / v2):
        return True
    if v2 <= v1 / 50 and _within_eps(pred=v2 * 100, gt=v1):
        return True
    elif v2 <= v1 / 500 and _within_eps(pred=v2 * 1000, gt=v1):
        return True
    elif v2 <= v1 / 50000 and _within_eps(pred=v2 * 100000, gt=v1):
        return True
    if math.ceil(v1 * 100) / 100 == math.ceil(v2 * 100) / 100:
        return True
    return _within_eps(pred=p, gt=gt)


def docmath_rule_acc(prediction, gt, answer_type):
    try:
        prediction = _docmath_normalize(prediction)
        assert answer_type in ["int", "float", "float64", "bool"], answer_type
        if isinstance(prediction, (str, int, float, bool)) or isinstance(prediction, list):
            if answer_type in ["bool"]:
                return int(prediction == bool(gt))
            if answer_type == "int":
                return int(_compare_two_numbers(prediction, int(gt)))
            if answer_type in ("float", "float64"):
                return int(_compare_two_numbers(prediction, float(gt)))
        return 0
    except Exception:
        return 0


def docmath_prediction(response: str) -> str:
    return docmath_extract_answer(remove_until(evalscope_completion(response)))


def frames_extract_answer(prediction: str) -> str:
    response = prediction.replace("*", "")
    if "the answer is" in response:
        return response.rsplit("the answer is", 1)[-1].strip().strip(".").strip()
    return ""


def frames_prediction(response: str) -> str:
    return frames_extract_answer(remove_until(evalscope_completion(response)))


def _frames_normalize(text):
    text = unicodedata.normalize("NFKD", str(text)).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split()).strip()


def frames_strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def frames_cem(response: str, target: str) -> bool:
    """score_frame.py: cover exact match of the target in the think-stripped output."""
    np_, nt = _frames_normalize(frames_strip_think(evalscope_completion(response))), _frames_normalize(target)
    if not nt:
        return False
    return bool(re.search(r"\b" + re.escape(nt) + r"\b", np_))


def frames_context(record) -> str:
    return "\n".join(f"{i['title']}\n{i['text']}" for i in record["wiki_items"])


LBV2_TEMPLATE = r"""Please read the following text and answer the questions below.

<text>
{document}
</text>

Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. Think step by step before answering.

{question}

{choices}""".strip()
# no LongBench-V2 command ships with their code (an assumption, see the protocol note): the user
# message is cut in its middle as their DocMath command does, to the same 131000 tokens, so the
# prompt and the 51200-token budget fit the 182272 the other scripts serve
LBV2_MAX_INPUT_TOKENS = DOCMATH_MAX_INPUT_TOKENS


def lbv2_parse(completion: str) -> str:
    """evalscope parse_answers on the FULL completion (trace included), single answer of A-D.
    Ours: the letter may come in the brackets of the prompt's own form, 'ANSWER: [B]' (theirs
    reads no answer there)."""
    match = re.search(r"(?i)^ANSWER\s*:\s*\[?([A-Za-z\d ,]+)\]?\s*(?:$|\n|\.)", completion, flags=re.MULTILINE)
    if match is None:
        match = re.search(r"(?i)ANSWER\s*:\s*\[?([A-Za-z\d ,]+)\]?(?:[^\w]|\n|$|\.)", completion)
    if match is None:
        for letter in reversed(completion):
            if letter.isupper():
                return letter
        return ""
    matched = match.group(1).strip().rstrip(".")
    return matched if matched in ("A", "B", "C", "D") else ""


def lbv2_score(response: str, gold: str) -> float:
    return float(lbv2_parse(evalscope_completion(response)).strip().lower() == gold.strip().lower())


# ------------------------------------------------------------------------------- loaders
def _item(tokenizer, messages, gold, **meta):
    return {"text": render(tokenizer, messages), "gold": gold, "meta": meta}


def load_golong_task(task: str, tokenizer, root: Path | None = None):
    """(items, scorer, defaults). Items carry the chat-rendered prompt, the scorer's gold and the
    per-item metadata the aggregation and the judge read back (`meta`)."""
    root = Path(root or data_root())
    horizon, rope, judged = SPECS[task]
    for rel in TASK_SOURCES[task]:
        if not (root / rel).exists():
            raise SystemExit(f"{task}: {root / rel} missing (python -m atom.eval.golong --prepare {root})")
    items = []
    if task.startswith("golong_mrcr"):
        name = TASK_SOURCES[task][0]
        for r in _jsonl(root / name):
            messages = r["prompt"]
            messages = json.loads(messages) if isinstance(messages, str) else messages
            messages = mrcr_truncate(messages, MRCR_MAX_INPUT_TOKENS[task], tokenizer)
            items.append(_item(tokenizer, messages, {"answer": r["answer"], "prefix": r["random_string_to_prepend"]},
                               id=r["id"], bin=r.get("bin"), needle_count=r.get("needle_count")))
        scorer = mrcr_score
    elif task == "golong_lbv1qa":
        with zipfile.ZipFile(root / "lbv1/data.zip") as z:
            for subset in LBV1_SUBSETS:
                rows = [json.loads(x) for x in z.read(f"data/{subset}.jsonl").decode("utf-8").splitlines() if x.strip()]
                for i, r in enumerate(rows):
                    ctx = lbv1_middle_truncate(r["context"], LBV1_MAX_CONTEXT_CHARS)
                    prompt = LBV1_TEMPLATE.format(context=ctx, question=r["input"])
                    items.append(_item(tokenizer, [{"role": "user", "content": prompt}], r["answers"],
                                       id=f"{subset}_{i}", subset=subset, question=r["input"]))

        def scorer(response, answers):  # their (unused) F1 as the stand-in until the judge runs
            pred = lbv1_prediction(response)
            return max(lbv1_f1(pred, a) for a in answers) if answers else 0.0
    elif task == "golong_corpusqa":
        for r in _jsonl(root / "corpusqa/128k_4domains.jsonl"):
            messages = [{"role": m["role"], "content": m["content"]} for m in r["prompt"]]
            items.append(_item(tokenizer, messages, r["answer"], id=r["id"], question=r["question"]))

        def scorer(response, gold):  # judge only: no rule score in their pipeline
            return 0.0
    elif task == "golong_docmath":
        for subset in DOCMATH_SUBSETS:
            for r in _jsonl(root / f"docmath/default_{subset}.jsonl"):
                gt = r["ground_truth"]
                message = DOC_TEMPLATE.format(context="\n".join(r["paragraphs"]), question=r["question"])
                message = truncate_middle_tokens(message, DOCMATH_MAX_INPUT_TOKENS, tokenizer)
                items.append(_item(tokenizer, [{"role": "user", "content": message}],
                                   {"answer": str(gt), "type": type(gt).__name__},
                                   id=r.get("question_id", ""), subset=subset, question=r["question"]))

        def scorer(response, gold):  # the rule half of max(rule, judge)
            return float(docmath_rule_acc(docmath_prediction(response), gold["answer"], gold["type"]))
    elif task == "golong_frames":
        for i, r in enumerate(_jsonl(root / "frames/test.jsonl")):
            items.append(_item(tokenizer, [{"role": "user", "content": DOC_TEMPLATE.format(
                context=frames_context(r), question=r["Prompt"])}], r["Answer"], id=i))

        def scorer(response, gold):  # CEM, the rule half of score_frame.py's max(CEM, judge)
            return float(frames_cem(response, gold))
    elif task == "golong_lbv2":
        for r in json.load(open(root / "lbv2/data.json", encoding="utf-8")):
            choices = "\n".join(f"{c}) {r['choice_' + c]}" for c in "ABCD")
            message = LBV2_TEMPLATE.format(document=r["context"], question=r["question"], choices=choices,
                                           letters="A,B,C,D")
            message = truncate_middle_tokens(message, LBV2_MAX_INPUT_TOKENS, tokenizer)
            items.append(_item(tokenizer, [{"role": "user", "content": message}], r["answer"],
                               id=r["_id"], subset=r["length"], difficulty=r["difficulty"]))
        scorer = lbv2_score
    else:
        raise ValueError(task)
    defaults = {"protocol": "GoLongRL (QwenLong-L1.5) evaluation", "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE, "top_p": TOP_P, "horizon": horizon, "rope_scaling": rope,
                "judged": judged, "items": len(items)}
    return items, scorer, defaults


def aggregate(task: str, predictions, scores=None) -> dict:
    """The benchmark's number (percent) from per-item scores (default: each prediction's score),
    by their aggregation: LongBench v1 QA averages its subset means, every other task its items
    (evalscope's report is the item mean over subsets); per-subset / per-bin means beside it."""
    scores = [p["score"] for p in predictions] if scores is None else scores
    key = "bin" if task.startswith("golong_mrcr") else "subset"
    groups = {}
    for p, s in zip(predictions, scores):
        if p.get(key) is not None:
            groups.setdefault(str(p[key]), []).append(s)
    per_group = {k: 100 * sum(v) / len(v) for k, v in sorted(groups.items())}
    if task == "golong_lbv1qa":
        score = sum(per_group.values()) / len(per_group) if per_group else None
    else:
        score = 100 * sum(scores) / len(scores) if scores else None
    return {"score": round(score, 2) if score is not None else None,
            f"per_{key}": {k: round(v, 2) for k, v in per_group.items()}, "items": len(scores)}


# ------------------------------------------------------------------------------ data prep
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def prepare(root: Path, tasks) -> None:
    """Download the pinned sources of `tasks` into root, after a disk preflight; every file is
    checked against its size and sha256 before it is moved into place."""
    import requests

    root.mkdir(parents=True, exist_ok=True)
    todo = sorted({rel for t in tasks for rel in TASK_SOURCES[t] if not (root / rel).exists()})
    need = sum(SOURCES[rel][1] for rel in todo)
    free = shutil.disk_usage(root).free
    print(f"golong prep: {len(todo)} files, {need / 2**30:.2f} GiB to fetch, {free / 2**30:.1f} GiB free on {root}")
    if free < need + 20 * 2**30:
        raise SystemExit(f"FATAL {free / 2**30:.1f} GiB free on {root}, need {need / 2**30:.2f} + 20 GiB headroom")
    for rel in todo:
        url, size, sha = SOURCES[rel]
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".partial")
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(partial, "wb") as f:
                for block in resp.iter_content(1 << 22):
                    f.write(block)
        got_size, got_sha = partial.stat().st_size, _sha256(partial)
        if got_size != size or got_sha != sha:
            raise SystemExit(f"FATAL {rel}: {got_size} bytes sha256 {got_sha}, expected {size} {sha}")
        partial.rename(dest)
        print(f"golong prep: {rel} ok ({size} bytes)")
    print(f"GOLONG PREP DONE {root} tasks={' '.join(tasks)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="fetch the pinned GoLongRL eval data")
    parser.add_argument("--prepare", type=Path, default=None, help="data root (default: GOLONG_DATA)")
    parser.add_argument("--tasks", nargs="*", default=list(SPECS), choices=list(SPECS))
    args = parser.parse_args(argv)
    prepare(args.prepare or data_root(), args.tasks)


if __name__ == "__main__":
    main()
