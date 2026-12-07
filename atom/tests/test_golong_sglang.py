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
"""atom.eval.golong_sglang end to end on the GoLong tests' tiny data, sglang.Engine replaced by a
streaming stand-in: the protocol's sampling and budgets reach the engine, a task's requests are
sent at once and the row counts the most decoding together, the rows have their layout (judged tasks keep their responses),
the first-token and decode times come from the stream, and the round's memory report is read from
the process's log; the engine keywords put dense on stock SGLang and the students on the plugin."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


class StreamingEngine:
    """sglang.Engine.async_generate(stream=True) as golong_sglang reads it (non-incremental streaming:
    intermediate chunks carry the token ids so far, the last the text and the finish); answers each
    prompt by its task's format; prints the round's memory report into the log when the last
    request of a round ends."""

    def __init__(self, log: Path, rounds: list):
        self.loop, self.log, self.rounds = asyncio.new_event_loop(), log, rounds
        self.calls, self.running, self.peak, self.done, self.finish, self.retractions = [], 0, 0, 0, "stop", 0

    async def async_generate(self, input_ids, sampling_params, stream=False):
        assert stream
        self.calls.append((len(input_ids), dict(sampling_params)))
        expected = self.rounds[0]

        async def chunks():
            self.running += 1
            self.peak = max(self.peak, self.running)
            for k in range(3):
                await asyncio.sleep(0.001)
                yield {"text": None, "output_ids": list(range(k + 1)), "meta_info": {"finish_reason": None}}
            self.running -= 1
            self.done += 1
            text = "w1 w2</think>The correct answer is (B). \\boxed{12.5}"
            if self.done == 1:  # the scheduler went idle once mid-task: a round of its own
                with open(self.log, "a") as f:
                    f.write("ATOM MEMORY round 1: KV in use peak 2.00 GiB of 90.00 GiB reserved (token slots 3 of 9); "
                            "SGLang live tokens peak 5 of 99 (0.50 GiB); decode reads kept 100.000000 dense "
                            "300.000000 over 5 request steps (ratio 3.0000); decode batch peak 2 requests\n")
            if self.done == expected:
                self.rounds.pop(0)
                self.done = 0
                with open(self.log, "a") as f:
                    f.write("ATOM MEMORY round 1: KV in use peak 3.25 GiB of 90.00 GiB reserved (token slots 7 of 9); "
                            "SGLang live tokens peak 11 of 99 (1.00 GiB); decode reads kept 250.000000 dense "
                            "1000.000000 over 12 request steps (ratio 4.0000); decode batch peak 3 requests\n")
            yield {"text": text, "output_ids": list(range(4)),
                   "meta_info": {"finish_reason": {"type": self.finish}, "completion_tokens": 4, "prompt_tokens": len(input_ids),
                                 "num_retractions": self.retractions}}

        return chunks()

    def shutdown(self):
        self.loop.close()


def test_rows_carry_the_protocol_memory_and_latency(tmp_path, monkeypatch):
    pytest.importorskip("tokenizers")
    import test_golong_eval as ge
    from atom.eval import golong, golong_sglang

    model = tmp_path / "model"
    ge.word_tokenizer(model)
    (model / "generation_config.json").write_text(json.dumps({"do_sample": True, "top_k": 20, "temperature": 0.6, "top_p": 0.95}))
    monkeypatch.setenv("GOLONG_DATA", str(ge.data_root(tmp_path / "data")))
    log = tmp_path / "run.log"
    log.write_text("start\n")
    items = {t: len(golong.load_golong_task(t, ge.word_tokenizer())[0]) for t in ("golong_docmath", "golong_lbv2")}
    engine = StreamingEngine(log, [items["golong_docmath"], items["golong_lbv2"]])
    made = []
    monkeypatch.setattr(golong_sglang, "make_engine",
                        lambda arm, path, args: made.append((arm, args.horizon, args.max_running)) or engine)
    results = tmp_path / "rows"
    argv = ["--model", str(model), "--name", "student-c163840-x", "--arm", "mw", "--tasks", "golong_docmath", "golong_lbv2",
            "--results-dir", str(results), "--log", str(log), "--memory-wait", "2"]
    assert golong_sglang.main(argv) == 0
    # every request of a task sent at once: the engine admits them (here all) and the row counts the most decoding
    # at most the largest task's items running at once
    assert made == [("mw", 182272, max(items.values()))] and engine.peak == max(items.values())
    assert len(engine.calls) == sum(items.values())
    for n, params in engine.calls:
        assert (params["temperature"], params["top_p"], params["top_k"]) == (0.7, 0.95, 20)
        assert (params["min_p"], params["repetition_penalty"]) == (0.0, 1.0)
        assert params["max_new_tokens"] == min(51200, 182272 - n)
        assert "ignore_eos" not in params
    doc = json.loads((results / "student-c163840-x.golong_docmath.evict.seed0.json").read_text())
    lb = json.loads((results / "student-c163840-x.golong_lbv2.evict.seed0.json").read_text())
    for row, judged in ((doc, True), (lb, False)):
        o = row["overall"]
        assert o["engine"] == "sglang" and o["arm"] == "mw" and o["horizon"] == 182272 and o["fill_context"]
        assert o["golong"]["judged"] == judged and o["samples"] == len(row["predictions"]) == len(row["requests"])
        # both rounds of the task: the peak over them, the reads summed
        assert o["kv_in_use_peak_gib"] == 3.25 and o["kv_reserved_gib"] == 90.0 and o["memory_rounds"] == 2
        assert (o["reads_kept"], o["reads_dense"], o["read_steps"]) == (350.0, 1300.0, 17) and o["capped_frac"] == 0.0
        assert o["compression_ratio_reads"] == round(1300 / 350, 4)
        # the scheduler's largest decode batch over the task's rounds; no request retracted
        assert o["decode_batch_peak"] == 3 and o["retracted"] == 0 and o["decode_ms_per_token_p50"] >= 0 and o["ttft_s_p50"] >= 0 and o["output_tokens_per_second"] > 0
        assert all(("response" in p) == judged for p in row["predictions"])
    assert lb["overall"]["accuracy"] == 1.0  # every gold is (B)
    import numpy as np

    tokens = np.load(str(results / "student-c163840-x.golong_lbv2.evict.seed0.json") + ".tokens.npz")
    assert list(tokens["offsets"]) == [3 * i for i in range(items["golong_lbv2"] + 1)]  # the stop token cut
    assert list(tokens["prompt_lengths"]) == [r["prompt_tokens"] for r in lb["requests"]]
    assert all({"id", "subset"} <= set(p) for p in doc["predictions"])
    assert all("arrivals" not in r for r in doc["requests"] + lb["requests"])
    # a second run finds every row and starts no engine
    assert golong_sglang.main(argv) == 0 and len(made) == 1


class LoadEngine:
    """An engine that holds at most ``capacity`` requests at once (the rest wait), generates each
    request's whole budget one token per chunk, and prints a round's memory report, with the most
    it decoded together, once idle."""

    def __init__(self, log: Path, capacity: int):
        self.loop, self.log, self.capacity = asyncio.new_event_loop(), log, capacity
        self.calls, self.running, self.peak, self.slots = [], 0, 0, None

    async def async_generate(self, input_ids, sampling_params, stream=False):
        assert stream
        self.calls.append((len(input_ids), dict(sampling_params)))
        self.slots = self.slots or asyncio.Semaphore(self.capacity)
        budget = sampling_params["max_new_tokens"]

        async def chunks():
            async with self.slots:
                self.running += 1
                self.peak = max(self.peak, self.running)
                for k in range(budget - 1):
                    await asyncio.sleep(0.002)
                    yield {"text": None, "output_ids": list(range(k + 1)), "meta_info": {"finish_reason": None}}
                await asyncio.sleep(0.002)
                self.running -= 1
            if self.running == 0:
                with open(self.log, "a") as f:
                    f.write(f"ATOM MEMORY round 1: KV in use peak {self.peak}.00 GiB of 90.00 GiB reserved; decode reads kept "
                            f"100.000000 dense 300.000000 over 5 request steps (ratio 3.0000); decode batch peak {self.peak} requests\n")
                self.peak = 0
            yield {"text": "x", "output_ids": list(range(budget)),
                   "meta_info": {"finish_reason": {"type": "length"}, "completion_tokens": budget, "prompt_tokens": len(input_ids)}}

        return chunks()

    def shutdown(self):
        self.loop.close()


def test_the_serving_sweep_measures_matched_loads_and_capacity(tmp_path, monkeypatch):
    pytest.importorskip("tokenizers")
    import test_golong_eval as ge
    from atom.eval import golong, golong_sglang

    model = tmp_path / "model"
    tok = ge.word_tokenizer(model)
    (model / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}))
    root = tmp_path / "data" / "mrcr"
    root.mkdir(parents=True)

    def records(n, words):
        return "".join(json.dumps({"id": f"c{words}_{i}", "prompt": [
            {"role": "user", "content": ge.words(words, i)}, {"role": "assistant", "content": ge.words(10, i + 3)},
            {"role": "user", "content": ge.words(5, i + 7)}]}) + "\n" for i in range(n))

    (root / "mrcr_0_128K.jsonl").write_text(records(2, 20) + records(3, 1500))  # the short ones are never prompts
    (root / "mrcr_128K_512K.jsonl").write_text(records(3, 3200))
    (root / "mrcr_512K_1M.jsonl").write_text("")
    monkeypatch.setenv("GOLONG_DATA", str(tmp_path / "data"))
    log = tmp_path / "run.log"
    log.write_text("start\n")
    engine, made = LoadEngine(log, capacity=3), []
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: made.append((arm, args.max_running, args.rope)) or engine)
    results = tmp_path / "rows"
    argv = ["--model", str(model), "--name", "student", "--arm", "mw", "--results-dir", str(results), "--log", str(log),
            "--memory-wait", "2", "--max-new-tokens", "6", "--in-flight", "2"]
    sweep = ["--serving-lengths", "200", "2000", "--capacity-tokens", "1000"]
    assert golong_sglang.main(argv + sweep) == 0
    # the engine admits at most the largest load, at the model's own positions
    assert made == [("mw", 5, {})]
    # per length an unrecorded load of two, then its loads: 2 + (2 + 5) at 200, 2 + 2 at 2000 (no capacity load: 1000 // 2000)
    assert len(engine.calls) == 9 + 4
    for n, params in engine.calls:
        assert params["ignore_eos"] is True and params["max_new_tokens"] == 6 and params["temperature"] == 0.7
    assert all(196 <= n <= 230 for n, _ in engine.calls[:9]) and all(1960 <= n <= 2030 for n, _ in engine.calls[9:])
    short = json.loads((results / "student.serving_mrcr_200.evict.seed0.json").read_text())
    long = json.loads((results / "student.serving_mrcr_2000.evict.seed0.json").read_text())
    assert short["overall"]["length"] == 200 and short["overall"]["max_new_tokens"] == 6 and short["overall"]["arm"] == "mw"
    assert [(ld["in_flight"], ld["capacity_probe"]) for ld in short["loads"]] == [(2, False), (5, True)]
    assert [ld["in_flight"] for ld in long["loads"]] == [2]
    for ld in short["loads"][:1] + long["loads"]:
        # every request decoding together: the steady span covers the tokens after the last first token
        assert ld["steady_ms_per_token_mean"] > 0 and ld["steady_ms_per_token_p50"] > 0 and 3 <= ld["steady_steps"] <= 5
        assert ld["decode_batch_peak"] == ld["in_flight"] == len(ld["requests"]) and ld["kv_in_use_peak_gib"] == ld["in_flight"]
        assert ld["compression_ratio_reads"] == 3.0 and all("arrivals" not in r for r in ld["requests"])
    probe = short["loads"][1]
    # five requests in an engine that holds three: no span with all of them decoding, and the batch is the capacity
    assert "steady_ms_per_token_mean" not in probe and probe["decode_batch_peak"] == 3 and len(probe["requests"]) == 5
    # a second run finds every row and starts no engine; tasks and a sweep do not mix
    assert golong_sglang.main(argv + sweep) == 0 and len(made) == 1
    with pytest.raises(AssertionError, match="--tasks or --serving-lengths"):
        golong_sglang.main(argv + sweep + ["--tasks", "golong_mrcr"])
    # too few conversations longer than a length: refused before an engine starts
    with pytest.raises(SystemExit, match="3 MRCR conversations longer than 2000 tokens, 4 needed"):
        golong_sglang.main(argv[:-2] + ["--in-flight", "4", "--serving-lengths", "2000", "--results-dir", str(tmp_path / "other")])
    assert len(made) == 1
    # a length past the model's positions: the longest MRCR file's conversations, under the YaRN recipe that reaches it
    (root / "mrcr_512K_1M.jsonl").write_text(records(3, 5200))
    again = LoadEngine(log, capacity=3)  # the first engine was shut down
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: made.append((arm, args.max_running, args.rope)) or again)
    assert golong_sglang.main(argv + ["--serving-lengths", "3100", "--results-dir", str(tmp_path / "far")]) == 0
    assert made[-1] == ("mw", 2, {"rope_parameters": golong.SPECS["golong_mrcr_128k_512k"][1], "max_position_embeddings": 524288})
    far = json.loads((tmp_path / "far" / "student.serving_mrcr_3100.evict.seed0.json").read_text())
    assert far["overall"]["horizon"] == 524288 and short["overall"]["horizon"] == 4096


def test_the_serving_sweep_of_memagent_serves_conversations(tmp_path, monkeypatch):
    """--arm memagent --serving-lengths: a request is one conversation of the arm over the cut MRCR
    conversation, every turn generating its whole budget; the capacity load counts by the turn; the
    steady decode time spans the turns; the engine stays at the model's own positions."""
    pytest.importorskip("tokenizers")
    import yaml

    import test_golong_eval as ge
    from atom.eval import golong_sglang

    model = tmp_path / "model"
    ge.word_tokenizer(model)
    (model / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}))
    root = tmp_path / "data" / "mrcr"
    root.mkdir(parents=True)
    for name, words in (("mrcr_0_128K.jsonl", 1500), ("mrcr_128K_512K.jsonl", 7000), ("mrcr_512K_1M.jsonl", 20)):
        (root / name).write_text("".join(json.dumps({"id": f"c{words}_{i}", "prompt": [
            {"role": "user", "content": ge.words(words, i)}, {"role": "assistant", "content": ge.words(10, i + 3)},
            {"role": "user", "content": ge.words(5, i + 7)}]}) + "\n" for i in range(4)))
    monkeypatch.setenv("GOLONG_DATA", str(tmp_path / "data"))
    cfg = yaml.safe_load((ROOT / "configs/qwen3_4b_rl_memagent_160k.yaml").read_text())
    cfg["memagent"].update(chunk=100, memory=4, problem=64, turn_max_tokens=5, max_model_len=2048)
    cfg["rl"]["max_tokens"] = 6
    config = tmp_path / "memagent.yaml"
    config.write_text(yaml.safe_dump(cfg))
    log = tmp_path / "run.log"
    log.write_text("start\n")
    engine, made = LoadEngine(log, capacity=3), []
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: made.append((arm, args.max_running, args.rope)) or engine)
    results = tmp_path / "rows"
    argv = ["--model", str(model), "--name", "base", "--arm", "memagent", "--config", str(config), "--results-dir", str(results),
            "--log", str(log), "--memory-wait", "2", "--max-new-tokens", "6", "--in-flight", "2",
            "--serving-lengths", "200", "5000", "--capacity-tokens", "700"]
    assert golong_sglang.main(argv) == 0
    # a conversation holds one turn (100 + 4 + 64 + 5 tokens): 700 // 173 conversations at either length; 5000
    # tokens are past the model's 4096 positions and need no recipe, a turn being the request
    assert made == [("memagent", 4, {})]
    for n, params in engine.calls:
        assert params["ignore_eos"] is True and params["max_new_tokens"] in (5, 6) and n < 600
    for length in (200, 5000):
        row = json.loads((results / f"base.serving_mrcr_{length}.memagent.seed0.json").read_text())
        o = row["overall"]
        assert o["arm"] == "memagent" and o["horizon"] == 4096 and o["length"] == length
        assert o["memagent"] == {"chunk": 100, "memory": 4, "problem": 64, "turn_max_tokens": 5, "memory_thinking": "off"}
        assert [(ld["in_flight"], ld["capacity_probe"]) for ld in row["loads"]] == [(2, False), (4, True)]
        for ld in row["loads"]:
            assert len(ld["requests"]) == ld["in_flight"]
            for r in ld["requests"]:
                chunks = -(-r["prompt_tokens"] // 100)
                assert 0.9 * length <= r["prompt_tokens"] <= length + 1100 and r["turns"] == chunks + 1
                assert r["completion_tokens"] == 5 * chunks + 6 and r["answer_tokens"] == 6 and r["finish"] == "length"
                assert r["memory_turns_capped"] == chunks and "turn_arrivals" not in r and "arrivals" not in r
        matched, probe = row["loads"]
        # two conversations decode their turns together; four in an engine that holds three: the batch is the capacity
        assert matched["steady_ms_per_token_mean"] > 0 and matched["steady_steps"] >= 2 and matched["decode_batch_peak"] == 2
        assert probe["decode_batch_peak"] == 3
    assert golong_sglang.main(argv) == 0 and len(made) == 1


def test_steady_turns_counts_only_the_spans_every_conversation_decodes_in():
    from atom.eval import golong_sglang

    a = {"turn_arrivals": [[(0.0, 1), (1.0, 2), (2.0, 3)], [(10.0, 1), (11.0, 2), (12.0, 3), (13.0, 4)]]}
    b = {"turn_arrivals": [[(1.0, 1), (1.5, 2), (2.0, 3), (3.0, 4)], [(11.0, 1), (13.0, 3)]]}
    # common spans (1, 2) and (11, 13): a 1 + 2 tokens in 1 + 2 s, b 2 + 2 tokens in 1 + 2 s
    assert golong_sglang.steady_turns([a, b]) == {"steady_ms_per_token_mean": 875.0, "steady_steps": 3}
    assert golong_sglang.steady_turns([a]) == {"steady_ms_per_token_mean": 1000.0, "steady_steps": 5}
    assert golong_sglang.steady_turns([a, {"turn_arrivals": [[(5.0, 1), (6.0, 2)]]}]) == {}


def test_the_engine_keywords_split_the_arms():
    from atom.eval import golong, golong_sglang
    from types import SimpleNamespace

    args = SimpleNamespace(horizon=182272, prefill_chunk=8192, mem_fraction=0.85, seed=0, swa_window=3072, swa_sinks=4,
                           snapkv_frac=0.15, max_running=500, rope={})
    dense = golong_sglang.engine_kwargs("dense", "/m", args, cuda=True)
    assert "attention_backend" not in dense and not dense["disable_cuda_graph"]
    assert json.loads(dense["json_model_override_args"]) == {"architectures": ["Qwen3ForCausalLM"]}  # stock SGLang's class
    assert dense["disable_radix_cache"]  # no prefix reuse the students' memory does not have
    mw, sw = (golong_sglang.engine_kwargs(arm, "/m", args, cuda=True) for arm in ("mw", "sw"))
    from sglang_atom import plugin

    swa, snapkv = (golong_sglang.engine_kwargs(arm, "/m", args, cuda=True) for arm in ("swa", "snapkv"))
    # the workload alike for every arm; the batch size, context and decode graphs SGLang's own; dense keeps
    # stock SGLang's defaults for everything else
    workload = ("max_running_requests", "chunked_prefill_size", "mem_fraction_static", "random_seed", "dtype", "disable_radix_cache",
                "disable_prefill_cuda_graph", "disable_flashinfer_autotune", "disable_cuda_graph")
    for kw in (dense, mw, sw, swa, snapkv):
        assert {k: kw[k] for k in workload} == {k: dense[k] for k in workload}
        assert kw["max_running_requests"] == 500 and not {"context_length", "cuda_graph_max_bs_decode"} & set(kw)
    assert "page_size" not in dense
    for kw, gate_only in ((mw, False), (sw, True), (swa, True), (snapkv, True)):
        assert kw["attention_backend"] == plugin.BACKEND and not kw["disable_decode_cuda_graph"]
        override = json.loads(kw["json_model_override_args"])
        assert override["dms_fused"] and all(override.get(k) == v for k, v in plugin.GATE_ONLY.items()) == gate_only
        assert "dms_chunk_admission" not in override  # SGLang's admission unless asked for
        # SWA(W, s): the one-shot path at window W - s, its sinks; the students' configs untouched
        assert (override.get("dms_window_size"), override.get("dms_baseline_sinks")) == (
            ((3068, 4) if kw is swa else (None, None)))
        # SnapKV: the one-shot path with the gate open and its keep fraction
        assert (override.get("dms_baseline_snapkv"), override.get("dms_initial_alpha_offset")) == (
            ((0.15, 1.0e4) if kw is snapkv else (None, None)))
    admitted = SimpleNamespace(**vars(args), chunk_admission=True)  # a student's prompts admitted by chunk, when asked
    assert json.loads(golong_sglang.engine_kwargs("mw", "/m", admitted, cuda=True)["json_model_override_args"])["dms_chunk_admission"] is True
    assert "dms_chunk_admission" not in golong_sglang.engine_kwargs("dense", "/m", admitted, cuda=True)["json_model_override_args"]
    # a YaRN task: its recipe and positions in every arm's model config, beside the arm's own keys
    args.rope = {"rope_parameters": golong.SPECS["golong_mrcr_128k_512k"][1], "max_position_embeddings": 524288}
    for arm in ("dense", "mw", "snapkv"):
        assert args.rope.items() <= json.loads(golong_sglang.engine_kwargs(arm, "/m", args, cuda=True)["json_model_override_args"]).items()


def test_an_aborted_request_fails_the_row_and_swa_refuses_a_trained_model(tmp_path, monkeypatch):
    pytest.importorskip("tokenizers")
    import test_golong_eval as ge
    from atom.eval import golong, golong_sglang

    model = tmp_path / "model"
    ge.word_tokenizer(model)
    monkeypatch.setenv("GOLONG_DATA", str(ge.data_root(tmp_path / "data")))
    log = tmp_path / "run.log"
    log.write_text("")
    engine = StreamingEngine(log, [len(golong.load_golong_task("golong_lbv2", ge.word_tokenizer())[0])])
    engine.finish = "abort"
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: engine)
    argv = ["--model", str(model), "--name", "m", "--tasks", "golong_lbv2", "--results-dir", str(tmp_path / "rows"),
            "--log", str(log), "--memory-wait", "2"]
    with pytest.raises(AssertionError, match="requests ended"):
        golong_sglang.main(argv + ["--arm", "mw"])
    retracting = StreamingEngine(log, [len(golong.load_golong_task("golong_lbv2", ge.word_tokenizer())[0])])
    retracting.retractions = 1  # a retracted SnapKV request would have its decode compacted too
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: retracting)
    (model / "config.json").write_text(json.dumps({"dms_initial_alpha_offset": -1000.0}))  # the fixed-policy start's
    with pytest.raises(AssertionError, match="SnapKV requests retracted"):
        golong_sglang.main(argv + ["--arm", "snapkv", "--snapkv-frac", "0.15"])
    assert not list((tmp_path / "rows").glob("*.json"))
    (model / "config.json").write_text(json.dumps({"dms_initial_alpha_offset": 5.0}))  # a trained student's
    for arm in (["--arm", "swa", "--swa-window", "3072"], ["--arm", "snapkv", "--snapkv-frac", "0.15"]):
        with pytest.raises(AssertionError, match="fixed-policy start"):
            golong_sglang.main(argv + arm)


TURN_BUDGET = 6
# a memory no run of the data's consecutive words holds
MEMORY, FINAL = "w9 w3 w27", "w1 w2</think>The correct answer is (B). \\boxed{12.5}"


class TurnEngine:
    """sglang.Engine.async_generate(stream=True) as run_requests reads it, for --arm memagent: a memory turn
    (known by its budget) writes MEMORY, every third one ending at its budget; a final turn answers
    and prints the engine's memory report into the log."""

    def __init__(self, log: Path, tokenizer):
        self.loop, self.log, self.tokenizer = asyncio.new_event_loop(), log, tokenizer
        self.calls, self.running, self.peak, self.memory_turns = [], 0, 0, 0

    async def async_generate(self, input_ids, sampling_params, stream=False):
        assert stream
        final = sampling_params["max_new_tokens"] != TURN_BUDGET
        self.calls.append((list(input_ids), dict(sampling_params)))

        async def chunks():
            self.running += 1
            self.peak = max(self.peak, self.running)
            for k in range(2):
                await asyncio.sleep(0.001)
                yield {"text": None, "output_ids": list(range(k + 1)), "meta_info": {"finish_reason": None}}
            self.running -= 1
            finish = "stop"
            if final:
                with open(self.log, "a") as f:
                    f.write("ATOM MEMORY round 1: KV in use peak 1.50 GiB of 90.00 GiB reserved; "
                            "decode batch peak 4 requests\n")
            else:
                self.memory_turns += 1
                finish = "length" if self.memory_turns % 3 == 0 else "stop"
            ids = self.tokenizer.encode(MEMORY, add_special_tokens=False) + [1]
            yield {"text": FINAL if final else MEMORY, "output_ids": ids,
                   "meta_info": {"finish_reason": {"type": finish}, "completion_tokens": len(ids),
                                 "prompt_tokens": len(input_ids), "num_retractions": 0}}

        return chunks()

    def shutdown(self):
        self.loop.close()


def test_a_memagent_row_is_the_arms_conversations(tmp_path, monkeypatch):
    """--arm memagent: every item one conversation of the arm (its config's chunk, memory and memory
    turn budget; the final turn under the protocol's budget and sampling, no box asked), all in flight
    at once, a turn's memory reaching the next turn's prompt; the items are the other arms' prompts."""
    pytest.importorskip("tokenizers")
    import yaml

    sys.path.insert(0, str(ROOT / "scripts"))
    import memagent_decode_probe as probe
    import test_golong_eval as ge
    from atom.eval import golong, golong_sglang

    model = tmp_path / "model"
    tokenizer = ge.word_tokenizer(model)
    (model / "generation_config.json").write_text(json.dumps({"do_sample": True, "top_k": 20, "temperature": 0.6, "top_p": 0.95}))
    monkeypatch.setenv("GOLONG_DATA", str(ge.data_root(tmp_path / "data")))
    cfg = yaml.safe_load((ROOT / "configs/qwen3_4b_rl_memagent_160k.yaml").read_text())
    cfg["memagent"].update(chunk=16, memory=2, problem=64, turn_max_tokens=TURN_BUDGET)
    config = tmp_path / "memagent.yaml"
    config.write_text(yaml.safe_dump(cfg))

    # the loaders' items as messages: they render to the prompts the other arms answer, cuts included
    for task in ("golong_mrcr", "golong_lbv2", "golong_corpusqa", "golong_docmath", "golong_frames", "golong_lbv1qa"):
        plain, as_messages = golong.load_golong_task(task, tokenizer)[0], golong.load_golong_task(task, golong_sglang.Messages(tokenizer))[0]
        assert [golong.render(tokenizer, json.loads(m["text"])) for m in as_messages] == [p["text"] for p in plain]
        assert [(m["gold"], m["meta"]) for m in as_messages] == [(p["gold"], p["meta"]) for p in plain]

    log = tmp_path / "run.log"
    log.write_text("start\n")
    engine, made = TurnEngine(log, tokenizer), []
    monkeypatch.setattr(golong_sglang, "make_engine", lambda arm, path, args: made.append((arm, args.max_running)) or engine)
    results = tmp_path / "rows"
    tasks = ("golong_lbv2", "golong_mrcr", "golong_docmath")
    argv = ["--arm", "memagent", "--config", str(config), "--model", str(model), "--name", "memagent-x", "--tasks", *tasks,
            "--results-dir", str(results), "--log", str(log), "--memory-wait", "1"]
    assert golong_sglang.main(argv) == 0
    loaded = {t: golong.load_golong_task(t, golong_sglang.Messages(tokenizer))[0] for t in tasks}
    largest = max(len(v) for v in loaded.values())
    # stock SGLang as the dense rows' engine; every conversation of the largest task in flight at once
    assert made == [("memagent", largest)] and engine.peak == largest
    assert golong_sglang.engine_kwargs("memagent", "/m", SimpleNamespace(prefill_chunk=8192, mem_fraction=0.85, seed=0,
                                       max_running=3, rope={}), cuda=True) == golong_sglang.engine_kwargs(
        "dense", "/m", SimpleNamespace(prefill_chunk=8192, mem_fraction=0.85, seed=0, max_running=3, rope={}), cuda=True)
    for _, params in engine.calls:
        assert (params["temperature"], params["top_p"], params["top_k"]) == (0.7, 0.95, 20)
        assert params["max_new_tokens"] in (TURN_BUDGET, 51200)  # the arm's memory turns, the protocol's answer
    assert "boxed" not in probe.TEMPLATE_FINAL
    for task in tasks:
        row = json.loads((results / f"memagent-x.{task}.memagent.seed0.json").read_text())
        o, items = row["overall"], loaded[task]
        assert o["arm"] == "memagent" and o["engine"] == "sglang" and o["max_new_tokens"] == 51200 and o["samples"] == len(items)
        assert o["memagent"] == {"chunk": 16, "memory": 2, "problem": 64, "turn_max_tokens": TURN_BUDGET, "memory_thinking": "off"}
        assert o["kv_in_use_peak_gib"] == 1.5 and o["decode_batch_peak"] == 4 and o["capped_frac"] == 0.0
        assert all(("response" in p) == o["golong"]["judged"] and "id" in p for p in row["predictions"])
        if o["golong"]["judged"]:
            assert all(p["response"] == FINAL for p in row["predictions"])
        assert len(row["requests"]) == len(items)
        for item, r in zip(items, row["requests"]):
            row_dict = {"messages": json.loads(item["text"]), "source": "golong"}
            context = tokenizer.encode(probe.context_of(row_dict), add_special_tokens=False)
            chunks = -(-len(context) // 16)
            assert r["prompt_tokens"] == len(context) and r["turns"] == chunks + 1 and chunks >= 2
            assert r["completion_tokens"] == 4 * (chunks + 1) and r["answer_tokens"] == 4 and r["finish"] == "stop"
            assert r["live_tokens_peak"] <= r["processed_tokens"] and r["ttft_s"] <= r["seconds"]
            assert "text" not in r and "output_ids" not in r
        assert 0 < sum(r["memory_turns_capped"] for r in row["requests"]) < sum(r["turns"] - 1 for r in row["requests"])
    lb = json.loads((results / "memagent-x.golong_lbv2.memagent.seed0.json").read_text())
    assert lb["overall"]["accuracy"] == 1.0  # every gold is (B)
    # the memory a turn wrote reaches the later prompts clipped to the arm's memory (2 tokens); a
    # conversation's first turn starts without one; one final turn per item
    prompts = {}
    for ids, params in engine.calls:
        prompts.setdefault(params["max_new_tokens"], []).append(tokenizer.decode(ids))
    assert all("w9 w3" in text and "w9 w3 w27" not in text for text in prompts[51200])
    assert sum("w9 w3" not in text for text in prompts[TURN_BUDGET]) == sum(len(v) for v in loaded.values())
    assert len(prompts[51200]) == sum(len(v) for v in loaded.values())
    import numpy as np

    tokens = np.load(str(results / "memagent-x.golong_lbv2.memagent.seed0.json") + ".tokens.npz")
    assert list(tokens["offsets"]) == [3 * i for i in range(len(loaded["golong_lbv2"]) + 1)]  # the final answers, stop cut
    # a second run finds every row and starts no engine
    assert golong_sglang.main(argv) == 0 and len(made) == 1
