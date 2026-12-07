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
"""The 4B 160K GoLongRL configs: the arms match on every knob but the memory, carry the
recipe's values, and their pool stage (scripts/rl_data.py golongrl) draws the seeded
subset, keeps its ids, drops the prompts verl's filter drops, and sizes the download
and checks the disk before it."""
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CONFIGS = {arm: ROOT / "configs" / f"qwen3_4b_rl_{arm}_160k.yaml" for arm in ("dense", "mw", "sw")}
# the knobs the memory sets; every other one is shared by the three arms
MW_VS_SW = {("model", "name"), ("dms", "multi_window_gate_only"), ("dms", "multi_window_scorer"),
            ("hf_trainer", "output_dir"), ("hf_trainer", "run_name")}
MW_VS_DENSE = {("model", "name"), ("dms", "initial_cr"), ("dms", "final_cr"), ("dms", "memory_reads_loss_weight"),
               ("dms", "memory_reads_hinge"), ("dms", "multi_window_key_gate"),
               *(("chunked_training", k) for k in (
                   "arm", "epsilon", "reads_law_exponent", "bucket_size", "force_dense", "attention_impl", "per_layer_capacity",
                   "noise_impl", "multi_window_noise_scheme", "compile_retention", "eval_rule_forward",
                   "scorer_warmup_steps", "exact_carry_gradient", "carried_scorer_grad", "tree_token_budget",
                   "layer_checkpoint")),
               ("hf_trainer", "fsdp_config"),  # the students checkpoint inside each decoder layer, dense around it
               ("hf_trainer", "output_dir"), ("hf_trainer", "run_name"),
               ("rl", "sglang_read_once"), ("rl", "sglang_read_once_colocated"),  # named in mw (dense: the default, read once)
               ("rl", "sglang_mem_fraction_colocated")}  # the students' memory needs less of the GPU beside the trainer


def _differing(a: dict, b: dict) -> set:
    return {(block, key) for block in set(a) | set(b) for key in set(a.get(block, {})) | set(b.get(block, {}))
            if a.get(block, {}).get(key, "absent") != b.get(block, {}).get(key, "absent")}


def test_the_arms_differ_only_in_the_memory():
    cfg = {arm: yaml.safe_load(path.read_text()) for arm, path in CONFIGS.items()}
    assert _differing(cfg["mw"], cfg["sw"]) == MW_VS_SW
    assert _differing(cfg["mw"], cfg["dense"]) == MW_VS_DENSE


def test_the_memagent_arm_is_the_dense_recipe_on_turns():
    """configs/qwen3_4b_rl_memagent_160k.yaml: the dense arm's data, rewards, selection, objective and
    optimizer; its own entries are the turns (memagent), the tree's shared prefix, and no sampler or
    eviction settings it does not read."""
    import rl_memagent
    import rl_rollout
    from atom.chunked_training import ChunkedTrainingConfig

    dense = yaml.safe_load(CONFIGS["dense"].read_text())
    cfg = yaml.safe_load((ROOT / "configs" / "qwen3_4b_rl_memagent_160k.yaml").read_text())
    assert _differing(cfg, dense) == {
        *(("dms", k) for k in set(dense["dms"]) - {"window_size", "initial_cr", "final_cr"}),
        *(("chunked_training", k) for k in ("shared_prompt_prefix", "epsilon", "scorer_learning_rate", "exact_carry_gradient")),
        *(("memagent", k) for k in cfg["memagent"]),
        ("hf_trainer", "output_dir"), ("hf_trainer", "run_name"),
        ("rl", "sglang_prompts_in_flight"), ("rl", "sglang_mem_fraction"), ("rl", "sampler_prefill_chunk")}
    rl = rl_rollout.rl_settings(cfg)
    m = rl_memagent.settings(cfg, rl)
    ct = ChunkedTrainingConfig(**{k: v for k, v in cfg["chunked_training"].items() if k != "enabled"})
    assert ct.shared_prompt_prefix and ct.shared_prompt_groups == rl["samples_per_prompt"] == cfg["hf_trainer"]["per_device_train_batch_size"]
    # a turn within the key-value memory the students hold at 160K (160K / 6.8)
    assert m.problem + m.chunk + m.memory + m.turn_max_tokens <= 24 * 1024 and m.final_max_tokens == rl["max_tokens"]


def test_the_configs_carry_the_recipe():
    import rl_rollout
    from atom.chunked_training import ChunkedTrainingConfig

    for arm, path in CONFIGS.items():
        cfg = yaml.safe_load(path.read_text())
        rl = rl_rollout.rl_settings(cfg)
        ct = ChunkedTrainingConfig(**{k: v for k, v in cfg["chunked_training"].items() if k != "enabled"})
        hf = cfg["hf_trainer"]
        assert (rl["groups"], rl["samples_per_prompt"], rl["max_rounds"], rl["max_tokens"], rl["max_input_tokens"]) == (
            128, 16, 32, 16384, 160 * 1024)
        assert rl["prompts_per_round"] == 128 and rl["temperature"] == 1.0 and rl["top_p"] == 1.0
        assert (rl["reward"], rl["advantage"], rl["sampler"], rl["pool_subset"]) == ("golongrl", "grpo", "sglang", 22965)
        assert rl["sglang_read_once"] and rl["sglang_read_once_colocated"]
        assert rl["sglang_prompts_in_flight"] == 8 and rl["min_groups"] == rl["groups"]
        assert rl["global_batch"] == 128 * 16 and rl["iterations"] == 75 and rl["keep_iterations"] == [25, 50, 75] and rl["rope_factor"] is None
        assert ct.policy_gradient_clip == (0.2, 0.28) and ct.policy_gradient_dual_clip == 3.0
        assert ct.policy_gradient_rollout_is == (0.5, 5.0, 1e-4) and not ct.lora_enabled and ct.train_embeddings
        assert cfg["data"]["row_length_ce"] and cfg["data"]["max_length"] % ct.chunk_size == 0
        assert 0 <= cfg["data"]["max_length"] - (160 * 1024 + 16 * 1024) < ct.chunk_size
        assert (hf["learning_rate"], hf["warmup_steps"], hf["lr_scheduler_type"], hf["weight_decay"]) == (
            2e-6, 5, "constant_with_warmup", 0.1)
        assert (hf["adam_beta1"], hf["adam_beta2"], hf["adam_epsilon"], hf["max_grad_norm"]) == (0.9, 0.999, 1e-8, 1.0)
        assert ct.shared_prompt_groups == 16 and hf["per_device_train_batch_size"] == 16
        # the trainer's chunk; the samplers' exact chunked prefill keeps its own
        assert (ct.chunk_size, rl["sampler_prefill_chunk"]) == (4096, 8192)
        assert (ct.tree_token_budget > 0) == (arm == "dense") and ct.exact_carry_gradient == (arm != "dense")
        # the students checkpoint inside each decoder layer, the dense tree step around it (never both)
        assert ct.layer_checkpoint == (arm != "dense") != hf["fsdp_config"]["activation_checkpointing"]
        assert "rope_scaling" not in cfg["model"] and cfg["model"]["tokenizer_name"] == "Qwen/Qwen3-4B-Thinking-2507"
        if arm != "dense":
            assert cfg["dms"]["initial_cr"] == cfg["dms"]["final_cr"] == 4.0 and cfg["dms"]["memory_reads_hinge"]
            assert ct.scorer_learning_rate == hf["learning_rate"]  # the eviction policy at the base weights' rate


def _parquet(path: Path, rows: list) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), str(path))


def test_the_pool_stage_draws_the_subset_and_filters_as_verl(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer unavailable: {e}")
    import rl_data

    rows = []
    for i in range(40):
        source = ("EM", "selection", "longbench_pro", "math_longcot_math_verify")[i % 4]
        extra = {"reward_mode": "T3.2 Single-Hop Fact QA" if source == "longbench_pro" else source, "question": "q", "split": "train",
                 "ground_truth": {"doc_ids": ["a"], "golden_label": "a", "summary": "English"}}
        rows.append({"data_source": source, "prompt": [{"role": "user", "content": "word " * (10 + 7 * i)}],
                     "ability": "x", "reward_model": {"ground_truth": extra["ground_truth"], "style": "rule"},
                     "extra_info": extra})
    shards = tmp_path / "hub"
    shards.mkdir()
    for k, name in enumerate(rl_data.GOLONGRL_SHARDS):
        _parquet(shards / Path(name).name, rows[k * 4 : (k + 1) * 4] if k < 10 else [])
    downloads, sized = [], []
    monkeypatch.setattr(rl_data, "GOLONGRL_ROWS", 40)
    import huggingface_hub

    class Api:
        def dataset_info(self, repo, revision, files_metadata):
            sized.append((repo, revision))
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=f, size=10) for f in rl_data.GOLONGRL_SHARDS])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, f, repo_type, revision: downloads.append((repo, f, revision)) or str(shards / Path(f).name))
    cfg = yaml.safe_load(CONFIGS["mw"].read_text())
    limit = len(rl_data.prompt_ids(tokenizer, rows[25]["prompt"]))
    cfg["rl"].update(pool=str(tmp_path / "pool" / "pool.jsonl"), pool_subset=30, max_input_tokens=limit)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    rl_data.main(["golongrl", "--config", str(config)])
    assert sized == [(rl_data.GOLONGRL_REPO, rl_data.GOLONGRL_REVISION)]
    assert [d[1] for d in downloads] == list(rl_data.GOLONGRL_SHARDS) and {d[2] for d in downloads} == {rl_data.GOLONGRL_REVISION}
    meta = json.loads((tmp_path / "pool" / "pool-meta.json").read_text())
    ids = json.loads((tmp_path / "pool" / "subset-ids.json").read_text())
    pool = [json.loads(line) for line in (tmp_path / "pool" / "pool.jsonl").read_text().splitlines()]
    import numpy as np

    assert ids == [f"golongrl-{i:05d}" for i in np.random.default_rng(42).permutation(40)[:30]]
    kept = [i for i in ids if len(rl_data.prompt_ids(tokenizer, rows[int(i.split("-")[1])]["prompt"])) <= limit]
    assert [r["id"] for r in pool] == kept and meta["rows"] == len(kept) and meta["dropped_overlong"] == 30 - len(kept) > 0
    assert sum(meta["task_mix"]["subset"].values()) == 30 and sum(meta["task_mix"]["release"].values()) == 40
    import rl_rollout

    rl_rollout.check_pool_meta(cfg["rl"])
    lazy = rl_rollout.LazyJsonl(tmp_path / "pool" / "pool.jsonl")
    assert len(lazy) == len(pool) and lazy[len(pool) - 1] == pool[-1] and lazy[0] == pool[0]
    # a second run leaves the pool as it is
    rl_data.main(["golongrl", "--config", str(config)])
    assert len(downloads) == len(rl_data.GOLONGRL_SHARDS)


def test_the_rollout_stages_refuse_what_the_recipe_cannot_sample():
    """Nucleus sampling below temperature 1 (the sampler's raw log-probs are the policy's only
    at temperature 1), a memory arm without the evaluation-rule forward, and batched groups
    outside the repo's own sampler."""
    import rl_rollout

    cfg = yaml.safe_load(CONFIGS["mw"].read_text())
    cfg["rl"]["top_p"] = 0.95
    cfg["chunked_training"]["policy_gradient_temperature"] = 0.6
    with pytest.raises(AssertionError, match="top_p"):
        rl_rollout.rl_settings(cfg)
    cfg = yaml.safe_load(CONFIGS["mw"].read_text())
    cfg["chunked_training"]["eval_rule_forward"] = False
    with pytest.raises(AssertionError, match="eval_rule_forward"):
        rl_rollout.rl_settings(cfg)
    cfg = yaml.safe_load(CONFIGS["mw"].read_text())
    cfg["rl"]["sample_groups_per_batch"] = 2
    with pytest.raises(AssertionError, match="sample_groups_per_batch"):
        rl_rollout.rl_settings(cfg)


def test_the_mrcr_pool_holds_per_length_the_longest_prompt_within_it(tmp_path, capsys):
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer unavailable: {e}")
    import rl_data

    def item(i, words, as_text):
        prompt = [{"role": "user", "content": "word " * words, "extra": 1}, {"role": "assistant", "content": "ok"},
                  {"role": "user", "content": "again"}]
        return json.dumps({"id": i, "prompt": json.dumps(prompt) if as_text else prompt, "answer": "a",
                           "random_string_to_prepend": "x"})

    (tmp_path / "mrcr").mkdir()
    (tmp_path / "mrcr" / "mrcr_0_128K.jsonl").write_text("\n".join(item(i, 20 * (i + 1), i % 2) for i in range(4)) + "\n")
    out = tmp_path / "pool.jsonl"
    with pytest.raises(SystemExit, match="mrcr_128K_512K.jsonl.*--prepare"):
        rl_data.main(["mrcr", "--data", str(tmp_path), "--lengths", "60", "--out", str(out)])
    (tmp_path / "mrcr" / "mrcr_128K_512K.jsonl").write_text(item(9, 200, 0) + "\n")
    sizes = {r["id"]: len(rl_data.prompt_ids(tokenizer, r["messages"])) for r in rl_data.mrcr_rows(tmp_path)}
    assert list(sizes) == ["mrcr-0", "mrcr-1", "mrcr-2", "mrcr-3", "mrcr-9"] and sorted(sizes.values()) == list(sizes.values())
    # a length between two prompts takes the shorter; two lengths finding one prompt keep it once
    limits = [sizes["mrcr-1"], sizes["mrcr-2"] - 1, sizes["mrcr-9"] + 5]
    rl_data.main(["mrcr", "--data", str(tmp_path), "--lengths", ",".join(map(str, limits)), "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["id"], r["meta"]["prompt_tokens"]) for r in rows] == [("mrcr-1", sizes["mrcr-1"]), ("mrcr-9", sizes["mrcr-9"])]
    assert all(set(m) == {"role", "content"} for r in rows for m in r["messages"]) and rows[0]["source"] == "mrcr"
    assert "MRCR DONE rows=2" in capsys.readouterr().out
    # the step profile reads the file as its pool
    import train_step_profile as tsp

    ids, source, _row = tsp.pick_prompt(out, tokenizer, sizes["mrcr-9"])
    assert source == "pool mrcr-9" and len(ids) == sizes["mrcr-9"]
    with pytest.raises(SystemExit, match="no MRCR prompt of at most 3 tokens"):
        rl_data.main(["mrcr", "--data", str(tmp_path), "--lengths", "3", "--out", str(out)])
    # a length above the second file's 512K reads the 512K-1M file too: missing, then found
    assert rl_data.mrcr_files([524288]) == rl_data.MRCR_FILES and rl_data.mrcr_files([8, 524289])[-1] == rl_data.MRCR_LONG_FILE
    with pytest.raises(SystemExit, match=r"mrcr_512K_1M.jsonl'\] missing .* golong_mrcr_512k_1m\)"):
        rl_data.main(["mrcr", "--data", str(tmp_path), "--lengths", "524289", "--out", str(out)])
    (tmp_path / "mrcr" / "mrcr_512K_1M.jsonl").write_text(item(12, 300, 0) + "\n")
    rl_data.main(["mrcr", "--data", str(tmp_path), "--lengths", "524289", "--out", str(out)])
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["mrcr-12"]


def test_the_lbv2_pool_holds_per_length_the_item_th_longest_whole_prompt_within_it(tmp_path, capsys):
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer unavailable: {e}")
    import rl_data

    from atom.eval import golong

    out = tmp_path / "pool.jsonl"
    with pytest.raises(SystemExit, match="lbv2/data.json missing .* golong_lbv2"):
        rl_data.main(["lbv2", "--data", str(tmp_path), "--lengths", "60", "--out", str(out)])
    (tmp_path / "lbv2").mkdir()
    records = [{"_id": f"q{i}", "context": "word " * 30 * (i + 1), "question": "Which?", "choice_A": "a", "choice_B": "b",
                "choice_C": "c", "choice_D": "d", "answer": "A", "length": "short", "difficulty": "easy", "domain": "x"}
               for i in range(4)]
    (tmp_path / "lbv2" / "data.json").write_text(json.dumps(records))
    sizes = {r["id"]: len(rl_data.prompt_ids(tokenizer, r["messages"])) for r in rl_data.lbv2_rows(tmp_path)}
    assert list(sizes) == ["lbv2-q0", "lbv2-q1", "lbv2-q2", "lbv2-q3"] and sorted(sizes.values()) == list(sizes.values())
    # the evaluation's prompt of the item, its document whole (the evaluation cuts it to its budget)
    items, _, _ = golong.load_golong_task("golong_lbv2", tokenizer, tmp_path)
    assert golong.LBV2_MAX_INPUT_TOKENS > max(sizes.values())
    assert [golong.render(tokenizer, r["messages"]) for r in rl_data.lbv2_rows(tmp_path)] == [i["text"] for i in items]
    limits = [sizes["lbv2-q1"], sizes["lbv2-q3"] + 5]
    for item, picked in ((0, ["lbv2-q1", "lbv2-q3"]), (1, ["lbv2-q0", "lbv2-q2"])):
        rl_data.main(["lbv2", "--data", str(tmp_path), "--lengths", ",".join(map(str, limits)), "--item", str(item), "--out", str(out)])
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert [(r["id"], r["meta"]["prompt_tokens"], r["source"]) for r in rows] == [(k, sizes[k], "lbv2") for k in picked]
        assert f"LBV2 DONE rows=2 item={item}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match=f"no LBV2 prompt of at most {limits[0]} tokens at item 2"):
        rl_data.main(["lbv2", "--data", str(tmp_path), "--lengths", str(limits[0]), "--item", "2", "--out", str(out)])
