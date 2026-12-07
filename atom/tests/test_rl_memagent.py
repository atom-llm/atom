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
"""scripts/rl_memagent.py on the RL tests' tiny pool, the engine replaced by a scripted one: the sample
stage writes a record per prompt with every turn's tokens and log-probabilities and resumes; the build
stage takes rl_rollout's selection on the final answers and writes every turn of the selected
conversations as a row whose targets the trainer's reader finds, rows with the same tokens sharing the
mean of their advantages."""
import asyncio
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]


class Scripted:
    """Every memory turn writes the same note; the final answers alternate between two codes."""

    def __init__(self, tokenizer):
        self.tokenizer, self.finals, self.prompts = tokenizer, 0, []
        self.stop = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def run(self, coroutine):
        return asyncio.run(coroutine)

    def close(self):
        pass

    async def one(self, prompt, budget):
        assert isinstance(prompt, list)  # token ids: the engine reads exactly the row's prompt
        text = self.tokenizer.decode(prompt)
        self.prompts.append(text)
        if "Updated memory:" in text:
            reply = "the code is somewhere"
        else:
            self.finals += 1
            reply = f"so</think>\nThe code is {'seven' if self.finals % 2 else 'nine'}."
        ids = self.tokenizer.encode(reply, add_special_tokens=False) + [self.stop]
        return {"text": reply, "output_tokens": len(ids), "input_tokens": len(prompt), "finish": "stop",
                "completion_ids": ids, "logprobs": [-0.25 * (k + 1) for k in range(len(ids))]}


def test_sample_and_build_write_every_turn_as_a_row(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pyarrow")
    import test_golongrl_end_to_end as golong
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    import memagent_decode_probe as probe
    import rl_memagent as ma
    import rl_rollout as rr
    from atom import rollout_targets as rt

    config = golong._config(tmp_path, "dense", tmp_path / "start")
    cfg = yaml.safe_load(config.read_text())
    cfg["memagent"] = {"chunk": 64, "memory": 8, "problem": 32, "turn_max_tokens": 40, "memory_thinking": "off",
                       "max_model_len": 1024, "mem_fraction": 0.5}
    cfg["rl"].update(sampler="sglang", sglang_prompts_in_flight=1)
    cfg["rl"].pop("sample_groups_per_batch"), cfg["rl"].pop("sampler_cuda_graph")
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    engine = Scripted(tokenizer)
    monkeypatch.setattr(ma, "make_engine", lambda *args: engine)
    monkeypatch.setattr(rr, "golongrl_reward", lambda sample, record: (
        (1.0, "correct") if "seven" in sample["text"] else (0.0, "zero")))
    it = tmp_path / "iter"
    common = ["--config", str(config), "--iter-dir", str(it), "--cursor", "0"]
    sample = ["sample", *common, "--model", str(tmp_path / "export"), "--num-shards", "2"]
    assert ma.main([*sample, "--shard", "0", "--launch", "a"]) == 0
    # the stream stops at the selection: the first two prompts' groups are informative, the third never starts
    records = rr.read_streamed(it, "samples-r*-s*.jsonl")
    assert sorted(records) == [0, 1] and all(len(r["samples"]) == 4 and r["prompt_ids"] == [] for r in records.values())
    rewards = rr.read_streamed(it, "rewards-*.jsonl")
    assert sorted(rewards) == [0, 1] and all(sorted(r["rewards"]) == [0.0, 0.0, 1.0, 1.0] for r in rewards.values())
    asked = len(engine.prompts)
    shutil.rmtree(it / "claims")  # as the loop does before a start
    assert ma.main([*sample, "--shard", "1", "--launch", "b"]) == 0
    assert len(engine.prompts) == asked  # a restart, or another process, samples nothing again
    capsys.readouterr()
    for r in records.values():
        for s in r["samples"]:
            # the final turn in rl_rollout's sample format, every turn under it
            assert s["turns"][-1]["completion_ids"] == s["completion_ids"] and len(s["turns"]) >= 2
            assert all(len(t["logprobs"]) == len(t["completion_ids"]) and t["finish_reason"] == "stop" for t in s["turns"])
    # memory turns without thinking: the prompt ends in the empty thinking block; the final turn's thinking is open
    assert all(p.endswith("<think>\n\n</think>\n\n") == ("Updated memory:" in p) for p in engine.prompts)

    assert ma.main(["build", *common]) == 0
    stats = json.loads((it / "stats.json").read_text())
    rows = rr._read_jsonl(it / "rows.jsonl")
    # the first two prompts' groups (their rewards differ), every turn of their four conversations a row
    turns = {i: len(records[i]["samples"][0]["turns"]) for i in (0, 1)}
    assert stats["informative"] == 2 and stats["memagent"]["conversations"] == 8
    assert stats["rows"] == len(rows) == 4 * (turns[0] + turns[1])
    targets = rt.RolloutTargets(it / "targets")
    by_id = {row["id"]: row for row in rows}
    for index in (0, 1):
        r = records[index]
        for j, s in enumerate(r["samples"]):
            for t, turn in enumerate(s["turns"]):
                row = by_id[f"{r['id']}#{j}@{t}"]
                start = row["completion_start"]
                assert row["token_ids"][start:] == turn["completion_ids"] and start == turn["prompt_tokens"]
                target = targets.lookup(row["token_ids"])
                assert target["positions"].tolist() == list(range(start, len(row["token_ids"])))
                np.testing.assert_allclose(target["old_logp"], turn["logprobs"])
                assert float(target["advantage"]) == pytest.approx(row["advantage"])
            final = by_id[f"{r['id']}#{j}@{len(s['turns']) - 1}"]
            # the final rows differ: each carries its conversation's own GRPO advantage
            assert final["reward"] == (1.0 if "seven" in s["text"] else 0.0) and (final["advantage"] > 0) == (final["reward"] == 1.0)
            # the first memory turn is the same row in the prompt's four conversations: the mean advantage, zero
            first = by_id[f"{r['id']}#{j}@0"]
            assert "No previous memory" in tokenizer.decode(first["token_ids"][: first["completion_start"]])
            assert first["advantage"] == pytest.approx(0.0, abs=1e-6)
    assert stats["memagent"]["rows_same_tokens"] > 0 and len(targets) == len(rows) - stats["memagent"]["rows_same_tokens"]
    # a group at a time: one turn of one prompt, its four conversations in sample order, sharing the turn's
    # prompt up to their memories
    assert stats["memagent"]["groups"] == turns[0] + turns[1]
    for g in range(stats["memagent"]["groups"]):
        group = rows[4 * g : 4 * g + 4]
        assert len({row["id"].split("#")[0] for row in group}) == 1 and len({row["id"].split("@")[1] for row in group}) == 1
        assert [row["id"].split("#")[1].split("@")[0] for row in group] == ["0", "1", "2", "3"]
        shared = tokenizer.decode(group[0]["token_ids"][: min(i for i in range(len(group[0]["token_ids"])) if any(
            row["token_ids"][i] != group[0]["token_ids"][i] for row in group) or i == group[0]["completion_start"] - 1)])
        assert "<problem>" in shared
    # --multiple: whole micro-batches on every rank, the last prompt's first memory turns leaving
    assert ma.main(["build", *common, "--multiple", "5"]) == 0
    kept = rr._read_jsonl(it / "rows.jsonl")
    dropped = (turns[0] + turns[1]) % 5
    assert len(kept) == len(rows) - 4 * dropped and dropped > 0
    # the last memory turns in file order: the second prompt's last ones before its final turn
    assert {row["id"] for row in rows} - {row["id"] for row in kept} == {
        f"{records[1]['id']}#{j}@{t}" for j in range(4) for t in range(turns[1] - 1 - dropped, turns[1] - 1)}


class TinyPolicy:
    """The engine's part played by the tiny start itself: every turn sampled from the model's own
    distribution, with its log-probabilities."""

    def __init__(self, directory: Path, eos: set):
        from transformers import AutoModelForCausalLM

        self.model, self.eos = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.float32).eval(), eos
        self.generator = torch.Generator().manual_seed(0)
        self.tokenizer = None

    def run(self, coroutine):
        return asyncio.run(coroutine)

    def close(self):
        pass

    async def one(self, prompt, budget):
        ids, tokens, logps, finish = list(prompt), [], [], "length"
        with torch.no_grad():
            for _ in range(min(budget, 6)):
                logp = self.model(torch.tensor([ids])).logits[0, -1].float().log_softmax(-1)
                token = int(torch.multinomial(logp.exp(), 1, generator=self.generator))
                tokens.append(token), logps.append(float(logp[token])), ids.append(token)
                if token in self.eos:
                    finish = "stop"
                    break
        return {"text": self.tokenizer.decode(tokens, skip_special_tokens=True), "output_tokens": len(tokens),
                "input_tokens": len(prompt), "finish": finish, "completion_ids": tokens, "logprobs": logps}


@pytest.mark.slow
def test_a_memagent_update_trains_on_the_samplers_policy(tmp_path, monkeypatch):
    """sample, build, config and the training entry on the tiny start: the trainer's log-probabilities of
    every turn's tokens are the sampler's (each row's prompt is what the sampler read), and the step moves
    the weights."""
    pytest.importorskip("pyarrow")
    import test_golongrl_end_to_end as golong
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    import memagent_decode_probe as probe
    import rl_memagent as ma
    import rl_rollout as rr

    start = golong._models(tmp_path)["dense"]
    # the arm's own config (configs/qwen3_4b_rl_memagent_160k.yaml), only its sizes shrunk
    config = golong._config(tmp_path, "memagent", start)
    cfg = yaml.safe_load(config.read_text())
    cfg["chunked_training"].pop("epsilon")
    cfg["chunked_training"].update(tree_token_budget=512)
    cfg["rl"].update(base_model=str(start), sampler="sglang", sglang_prompts_in_flight=2)
    cfg["rl"].pop("sample_groups_per_batch"), cfg["rl"].pop("sampler_cuda_graph")
    cfg["memagent"].update(chunk=64, memory=8, problem=32, turn_max_tokens=8, max_model_len=1024)
    cfg["hf_trainer"].update(learning_rate=1e-3, warmup_steps=0)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    engine = TinyPolicy(start, set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])))
    engine.tokenizer = tokenizer
    monkeypatch.setattr(ma, "make_engine", lambda *args: engine)
    # random answers score 0 under the rule rewards: the parity of an answer's tokens gives groups whose rewards differ
    monkeypatch.setattr(rr, "golongrl_reward", lambda sample, record: (float(sum(sample["completion_ids"]) % 2), "test"))
    it = tmp_path / "iter"
    common = ["--config", str(config), "--iter-dir", str(it)]
    assert ma.main(["sample", *common, "--cursor", "0", "--model", str(tmp_path / "export")]) == 0
    assert ma.main(["build", *common, "--cursor", "0"]) == 0
    train_config = it / "train-config.yaml"
    assert ma.main(["config", *common, "--iteration", "0", "--gpus", "1", "--out", str(train_config),
                    "--output-dir", str(tmp_path / "out")]) == 0
    stats = json.loads((it / "stats.json").read_text())
    trained = yaml.safe_load(train_config.read_text())
    assert trained["hf_trainer"]["gradient_accumulation_steps"] == stats["memagent"]["groups"] and trained["hf_trainer"]["max_steps"] == 1
    golong._run(tmp_path, "import atom.training.data as d\nfrom pathlib import Path\n"
                          f"d._get_module_dir = lambda: Path({str(it / 'module')!r})\n"
                          "from models.qwen3.train import main\n"
                          f"sys.argv = ['train', '--config', {str(train_config)!r}, '--prepare-dataset-only']; main()\n"
                          f"sys.argv = ['train', '--config', {str(train_config)!r}]; main()\n")
    state = json.loads((tmp_path / "out" / "checkpoint-1" / "trainer_state.json").read_text())
    logged = [h for h in state["log_history"] if "gl_pg_logp_mismatch" in h]
    assert len(logged) == 1, state["log_history"]
    # the loop's first-step gate, far inside it: the trainer reads each turn as the sampler did
    assert logged[0]["gl_pg_logp_mismatch"] < 1e-4 and abs(logged[0]["gl_pg_ratio_mean"] - 1) < 1e-4, logged[0]
    assert logged[0]["grad_norm"] > 0, logged[0]

