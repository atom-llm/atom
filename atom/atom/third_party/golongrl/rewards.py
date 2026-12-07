# SPDX-FileCopyrightText: Copyright 2024 Bytedance Ltd. and/or its affiliates; Copyright (c) 2026 Imperial College London. All rights reserved.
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
"""GoLongRL's rule rewards, ported from its verl fork (Train/verl/verl/utils/reward_score:
__init__.default_compute_score and the modules it routes to) for the data sources of
Kwai-Klear/GoLongRL: longbench_pro, EM, math_longcot_math_verify, selection and
multitableqa_pretraining. ``compute_score`` takes the row's data_source,
reward_model.ground_truth and extra_info and the response decoded as verl decodes it
(skip_special_tokens); the bodies are theirs."""

from __future__ import annotations

import json
import re
from collections import Counter
from itertools import combinations
from typing import List

SOURCES = ("longbench_pro", "EM", "math_longcot_math_verify", "selection", "multitableqa_pretraining")
PENALTY = 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    """default_compute_score of the fork for the dataset's data sources."""
    if "</think>" not in solution_str:
        return PENALTY
    if solution_str.count("<think>") > 1 or solution_str.count("</think>") > 1:
        return PENALTY
    if "math_longcot_math_verify" in data_source:
        if isinstance(ground_truth, list):
            ground_truth = ground_truth[-1]
        golden_label = ground_truth if isinstance(ground_truth, str) else ground_truth["golden_label"]
        res = math_dapo_compute_score(solution_str, golden_label, is_longcot=True, is_use_math_verify=True)
    elif data_source == "longbench_pro":
        if isinstance(ground_truth, list):
            ground_truth = ground_truth[-1]
        res = long_bench_pro_compute_score(solution_str, ground_truth["doc_ids"], extra_info["reward_mode"], ground_truth["summary"])
    elif data_source == "multitableqa_pretraining":
        res = multitableqa_compute_score(solution_str, ground_truth)
    elif data_source == "selection":
        resp_rm_think = solution_str.split("</think>")[-1]
        if isinstance(ground_truth, list):
            ground_truth = ground_truth[-1]
        res = multi_choices_compute_score(resp_rm_think, ground_truth)
    elif data_source == "EM":
        resp_rm_think = solution_str.split("</think>")[-1]
        if isinstance(ground_truth, list):
            ground_truth = ground_truth[-1]
        res = em_compute_score(resp_rm_think, ground_truth)
    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")
    if isinstance(res, dict):
        return res
    elif isinstance(res, (int, float, bool)):
        return float(res)
    else:
        return float(res[0])


# ---------------------------------------------------------------- EM_judge.py


def em_compute_score(solution_str: str, ground_truth) -> float:
    solution_str = solution_str.strip()
    label = ground_truth["golden_label"]
    if label.strip() == solution_str.strip():
        return 1.0
    return 0.0


# ------------------------------------------------------------ multi_choices.py


def extract_answer(response):
    response = response.replace('*', '')
    match = re.search(r'The correct answer is \(([A-D])\)', response)
    if match:
        return match.group(1)
    else:
        match = re.search(r'The correct answer is ([A-D])', response)
        if match:
            return match.group(1)
        else:
            return None


def multi_choices_compute_score(solution_str: str, ground_truth) -> float:
    label = ground_truth["golden_label"]
    extract = extract_answer(solution_str)
    label_extract = extract_answer(label)
    if extract is None:
        return 0.0
    if extract == label or extract == label_extract:
        return 1.0
    return 0.0


# ------------------------------------------------------------- multitableqa.py


def strip_answer(text):
    return text.partition("<answer>")[2].partition("</answer>")[0].strip() if "<answer>" in text else text.strip()


def multitableqa_compute_score(solution_str, answer) -> float:
    if isinstance(answer, dict) and "golden_label" in answer:
        try:
            answer = json.loads(answer["golden_label"])
        except (json.JSONDecodeError, TypeError):
            return 0.0
    try:
        pred = json.loads(strip_answer(solution_str)).get("data", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        pred = []

    def to_key(r):
        return tuple(str(v) for v in r) if isinstance(r, list) else str(r)

    if not isinstance(pred, list):
        return 0.0
    ans_list = answer.get("data", []) if isinstance(answer, dict) else []
    pred_counter = Counter(to_key(r) for r in pred)
    gold_counter = Counter(to_key(r) for r in ans_list)
    matches = sum((pred_counter & gold_counter).values())
    total = len(pred) + len(ans_list) - matches
    return matches / total if total > 0 else 0.0


# ---------------------------------------------- math_dapo.py (the math_verify path)

CORRECT_SCORE, INCORRECT_SCORE = 1.0, 0.0  # reward_config.ScoringConfig


def math_verify_from_sky(solution_str: str, ground_truth: str):
    from math_verify import parse
    from math_verify import verify as m_verify

    ground_truth = [ground_truth] if isinstance(ground_truth, str) else ground_truth
    try:
        math_verify_parsed = parse(solution_str, parsing_timeout=5)
    except Exception:
        return INCORRECT_SCORE
    if len(math_verify_parsed) < 2:
        return INCORRECT_SCORE
    if math_verify_parsed[1] in ground_truth:
        return CORRECT_SCORE
    for gt in ground_truth:
        try:
            if m_verify(parse(f"\\boxed{{{gt}}}", parsing_timeout=5), math_verify_parsed, timeout_seconds=5):
                return CORRECT_SCORE
        except Exception:
            continue
    return INCORRECT_SCORE


def math_dapo_compute_score(solution_str: str, ground_truth: str, is_longcot: bool = False, is_use_math_verify=False) -> float:
    assert is_use_math_verify, "the dataset's math rows score through math_verify"
    solution_str = solution_str[-500:]
    return math_verify_from_sky(solution_str, ground_truth)


# ------------------------------------------------------------ long_bench_pro.py


def get_answer_area(text: str) -> str:
    if "[Answer]" in text or "[答案]" in text:
        if "[Answer]" in text:
            last_answer_start = text.rfind('[Answer]')
            if last_answer_start != -1:
                text = text[last_answer_start + 8:]
        else:
            last_answer_start = text.rfind('[答案]')
            if last_answer_start != -1:
                text = text[last_answer_start + 4:]
    return text.strip()


def fix_space(text: str) -> str:
    return ' '.join(text.split())


def normalize_answers(answers: List[str]) -> List[str]:
    return [fix_space(a.lower().strip()) for a in answers]


def normalize_prediction(prediction: str) -> List[str]:
    return [fix_space(p.strip()) for p in get_answer_area(prediction).lower().split("\n")]


def normalize_prediction_abstract(abstract: str) -> str:
    return fix_space(abstract.lower().strip())


def Accuracy(answers: List[str], prediction: str) -> float:
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if len(answers) == 0 or len(predictions) == 0:
        return 0.0
    return 1.0 if answers[0] == predictions[0] else 0.0


def F1_Score(answers: List[str], prediction: str) -> float:
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    answer_set = set(answers)
    prediction_set = set(predictions)
    common = answer_set & prediction_set
    if len(common) == 0 or len(prediction_set) == 0 or len(answer_set) == 0:
        return 0.0
    precision = len(common) / len(prediction_set)
    recall = len(common) / len(answer_set)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def SubEM(answers: List[str], prediction: str) -> float:
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if len(answers) == 0 or len(predictions) == 0:
        return 0.0
    score = 0.0
    for a in answers:
        if a in predictions:
            score += 1.0
    return score / len(answers)


def Summary_Max_Rouge_L(answers: List[str], prediction: str, is_zh: bool) -> float:
    import jieba
    from rouge import Rouge

    if is_zh:
        answers = [" ".join(list(jieba.cut(a, cut_all=False))) for a in answers]
        prediction = " ".join(list(jieba.cut(prediction, cut_all=False)))
    rouge_evaluator = Rouge()
    try:
        scores = rouge_evaluator.get_scores([prediction] * len(answers), answers, avg=False)
    except:  # noqa: E722 (theirs: any failure scores 0)
        return 0.0
    return max([score["rouge-l"]["f"] for score in scores])


def Summary(answers: List[str], prediction: str, is_zh: bool) -> float:
    answers = normalize_answers(answers)
    prediction = normalize_prediction_abstract(prediction)
    if len(answers) == 0 or not prediction:
        return 0.0
    return Summary_Max_Rouge_L(answers, prediction, is_zh)


def NDCG(answers: List[str], prediction: str) -> float:
    import pytrec_eval

    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if len(answers) == 0 or len(predictions) == 0:
        return 0.0
    k_value = len(answers)
    answers_dict = {'query': {a: len(answers) - i for i, a in enumerate(answers)}}
    predictions_dict = {'query': {p: len(predictions) - i for i, p in enumerate(predictions)}}
    ndcg_string = "ndcg_cut." + str(k_value)
    evaluator = pytrec_eval.RelevanceEvaluator(answers_dict, {ndcg_string})
    scores = evaluator.evaluate(predictions_dict)
    ndcg = 0.0
    for query_id in scores.keys():
        ndcg += scores[query_id]["ndcg_cut_" + str(k_value)]
    return ndcg / len(scores)


def Pairwise_Accuracy(answers: List[str], prediction: str) -> float:
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if len(answers) <= 1 or len(predictions) <= 1:
        return 0.0
    n_total = len(predictions) * (len(predictions) - 1) // 2
    prediction_indices = {p: i for i, p in enumerate(predictions)}
    n_correct = 0
    for a, b in combinations(answers, 2):
        if a in prediction_indices and b in prediction_indices:
            if prediction_indices[a] < prediction_indices[b]:
                n_correct += 1
    return n_correct / n_total


TASK_METRIC_CONFIG = {
    "T1.1 Global Cohesive Retrieval": "NDCG",
    "T1.2 Key-Snippet Retrieval": "NDCG",
    "T2.1 Global Timeline Reconstruction": "Pairwise_Accuracy",
    "T2.2 Local Causal Chain Sorting": "Pairwise_Accuracy",
    "T3.1 Multi-Doc Integration QA": "Accuracy",
    "T3.2 Single-Hop Fact QA": "Accuracy",
    "T4.1 Global-Coverage Constrained Summary": "Summary",
    "T4.2 Query-Focused Summary": "Summary",
    "T5.1 Full-Sentence Citation Alignment": "F1_Score",
    "T5.2 Key-Statement Citation Alignment": "F1_Score",
    "T6.1 Large-Scale Document Clustering": "SubEM",
    "T6.2 Targeted Subset Cluster Identification": "F1_Score",
    "T6.3 Global Frequency Analysis": "Pairwise_Accuracy",
    "T7.1 Global Conflict & Inconsistency Localization": "F1_Score",
    "T7.2 Targeted Rule or Condition Violation Detection": "F1_Score",
    "T7.3 Comprehensive Error & Anomaly Sweep": "F1_Score",
    "T8.1 Structured Multi-Source Consistency Verification": "SubEM",
    "T8.2 Single-Source Targeted Aggregation": "SubEM",
    "T8.3 Long-Context Procedural State Tracking": "SubEM",
    "T9.1 Dependency-Aware Multi-Version Impact Analysis": "F1_Score",
    "T9.2 Localized Interface Change Detection": "F1_Score",
    "T10.1 Large-Scale In-Context Rule Induction": "SubEM",
    "T10.2 Targeted Example-Based Rule Induction": "SubEM",
    "T11.1 Long-Range Entity & Commitment Tracking": "Accuracy",
    "T11.2 Short-Range Reference Resolution & State Query": "Accuracy",
}


def long_bench_pro_compute_score(model_output: str, ground_truth: List[str], sub_task: str, language: str = "English") -> float:
    if not model_output or not model_output.strip():
        return 0.0
    if not ground_truth or len(ground_truth) == 0:
        return 0.0
    metric_name = TASK_METRIC_CONFIG.get(sub_task)
    if not metric_name:
        raise ValueError(f"Unknown sub_task: {sub_task}")
    try:
        is_zh = (language == "Chinese")
        if metric_name == "NDCG":
            score = NDCG(ground_truth, model_output)
        elif metric_name == "Pairwise_Accuracy":
            score = Pairwise_Accuracy(ground_truth, model_output)
        elif metric_name == "Accuracy":
            score = Accuracy(ground_truth, model_output)
        elif metric_name == "F1_Score":
            score = F1_Score(ground_truth, model_output)
        elif metric_name == "SubEM":
            score = SubEM(ground_truth, model_output)
        elif metric_name == "Summary":
            score = Summary(ground_truth, model_output, is_zh)
        else:
            raise ValueError(f"Unknown metric: {metric_name}")
        assert 0.0 <= score <= 1.0, f"Score {score} not in [0, 1]"
        return score
    except Exception:
        return 0.0


def task_of(data_source: str, extra_info: dict | None) -> str:
    """The reward type a row is scored by (the dataset's data_source; longbench_pro
    rows by their metric), for per-task statistics."""
    if data_source == "longbench_pro":
        return f"longbench_pro/{TASK_METRIC_CONFIG[extra_info['reward_mode']]}"
    return data_source
