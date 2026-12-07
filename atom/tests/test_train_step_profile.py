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
"""The step profile (scripts/train_step_profile.py): main() end to end on CPU with a tiny model
of the 4B shape family (every arm, two layer counts, the pool prompt, the students'
own weights, the per-layer and extrapolated tables), the memory sweep and the whole-model
training-cost sweep."""
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

TOKENIZER = "Qwen/Qwen3-4B-Thinking-2507"
ANSWERS = "1,1,2,2,3,3,4,4,5,5,6,6,7,8,12,18"
# each run's process on CPU: FlexAttention vectorised over its index grid (macOS CPU has none),
# no torch.compile, the dataset maps in process
SITE = r'''
import sys
sys.path[:0] = [{root!r}]
import torch
import atom.attention as attention_module, atom.chunked_training as chunked_module, atom.training.data as data_module


def flex_attention(query, key, value, score_mod=None, scale=None, enable_gqa=False, block_mask=None, **kwargs):
    b, hq, sq, d = query.shape
    if enable_gqa and key.shape[1] != hq:
        key, value = (t.repeat_interleave(hq // key.shape[1], dim=1) for t in (key, value))
    scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), key.float()) * (d**-0.5 if scale is None else scale)
    grid = [torch.arange(n).view([-1 if i == j else 1 for j in range(4)]) for i, n in enumerate(scores.shape)]
    if score_mod is not None:
        scores = score_mod(scores, *grid)
    mask_mod = getattr(block_mask, "mask_mod", block_mask)
    if mask_mod is not None:
        scores = scores.masked_fill(~mask_mod(*grid).expand_as(scores), float("-inf"))
    out = torch.einsum("bhqk,bhkd->bhqd", torch.nan_to_num(scores.softmax(-1), nan=0.0), value.float())
    return out.to(query.dtype)


attention_module.flex_attention = chunked_module.flex_attention = flex_attention
torch.compile = lambda fn=None, **_k: fn if fn is not None else (lambda f: f)
data_module._DEFAULT_TOKENIZE_NUM_PROC = data_module._DEFAULT_FILTER_NUM_PROC = 1
'''


def _tiny_base(path: Path, positions: int = 4096) -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=positions,
                         tie_word_embeddings=True)
    Qwen3ForCausalLM(config).save_pretrained(path)
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(path)


@pytest.mark.slow
def test_every_arm_profiles_end_to_end_on_cpu(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    try:
        _tiny_base(tmp_path / "base")
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer not in the HF cache")
    import train_step_profile as tsp

    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE.format(root=str(ROOT)))
    for name, value in (("PYTHONPATH", str(site)), ("ATOM_DISABLE_CORE_COMPILE", "1"), ("HF_HUB_OFFLINE", "1"),
                        ("WANDB_MODE", "disabled"), ("TOKENIZERS_PARALLELISM", "false"), ("OMP_NUM_THREADS", "2"),
                        ("MKL_NUM_THREADS", "2")):
        monkeypatch.setenv(name, value)
    # the pool: the longest prompt within the cap is the second
    messages = [{"role": "user", "content": "Read this and answer: the cat sat on the mat."}]
    long = [{"role": "user", "content": "word " * 200}]
    pool = [{"id": "golongrl-00001", "messages": long, "meta": {"prompt_tokens": 214}},
            {"id": "golongrl-00002", "messages": messages, "meta": {"prompt_tokens": 22}}]
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    code = tsp.main(["--out", str(tmp_path / "out"), "--layers", "1,2", "--pool", str(tmp_path / "pool.jsonl"),
                     "--prompt-tokens", "100", "--answers", ANSWERS,
                     "--mw", str(tmp_path / "base"), "--sw", str(tmp_path / "base"),
                     "--set", "chunked_training.chunk_size=16", "--set", "chunked_training.bucket_size=16",
                     "--set", "dms.window_size=4", "--set", "dms.paged_attention_block_size=1",
                     "--set", f"rl.base_model={tmp_path / 'base'}"])
    out = capsys.readouterr().out
    assert code == 0 and "STEP PROFILE DONE" in out, out[-3000:]
    assert "prompt 22 tokens (pool golongrl-00002)" in out and "rows padded to 48" in out
    for arm in ("dense", "sw", "mw"):
        for layers in (1, 2):
            assert f"STEP {arm} layers {layers} PASS" in out
    # the tables: measured, per decoder layer, extrapolated, each student over dense
    assert "INFO EXTRAPOLATED to 36 layers" in out and re.search(r"INFO attention fwd +[-\d.]+ +[-\d.]+ +[-\d.]+", out)
    assert "sw/dense" in out and "mw/dense" in out
    results = {(arm, n): json.loads((tmp_path / "out" / f"{arm}-L{n}" / "result.json").read_text())
               for arm in ("dense", "sw", "mw") for n in (1, 2)}
    for (arm, n), result in results.items():
        table = result["breakdown"]["table"]
        sweep = sum(row["sweep"] for row in table.values())
        # the students' exact carry sweeps; dense trains its tree without one
        assert (sweep > 0) == (arm != "dense"), (arm, n, sweep)
        assert (table["retention/scorer/gate"]["forward"] > 0) == (arm != "dense"), (arm, n)
        assert table["attention"]["forward"] > 0 and table["attention"]["backward"] > 0, (arm, n)
        assert len(result["step_wall_s"]) == 3 and result["logs"]["gl_dms_simulated_attention_cr"] >= 1.0
        # the students' first step counted their tiles; dense has no tiled attention
        census = result["tile_census"]
        assert (census.get("forward tiles", 0) > 0 and census.get("key side tiles", 0) > 0) == (arm != "dense"), arm
        assert (f"INFO TILE CENSUS {arm} layers {n} (first step, hard table): forward tiles " in out) == (arm != "dense")
    # a student arm without its trained student, or no pool prompt within the cap: no run
    for extra, message in ((["--arms", "mw"], "FATAL the trained student of ['mw']"),
                           (["--mw", "m", "--sw", "s", "--prompt-tokens", "5"], "FATAL no pool prompt of at most 5 tokens")):
        with pytest.raises(SystemExit, match=re.escape(message)):
            tsp.main(["--out", str(tmp_path / "none"), "--pool", str(tmp_path / "pool.jsonl"), "--answers", ANSWERS,
                      "--set", f"rl.base_model={tmp_path / 'base'}", *extra])
    # the smaller layer count reads the larger model's weights
    assert (tmp_path / "out" / "model-mw" / "L1" / "model.safetensors").is_symlink()
    assert json.loads((tmp_path / "out" / "model-mw" / "L1" / "config.json").read_text())["num_hidden_layers"] == 1


@pytest.mark.slow
def test_the_memory_sweep_runs_every_arm_and_the_control_on_cpu(tmp_path, monkeypatch, capsys):
    """--lengths: per length the longest pool prompt within it (a prompt found twice runs
    once), dense, a student and the eviction-off control (the mw student with gate and scorer
    zero), two steps per run; each run's compression and the sweep table with one slope per arm."""
    pytest.importorskip("transformers")
    try:
        _tiny_base(tmp_path / "base")
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer not in the HF cache")
    import train_step_profile as tsp

    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE.format(root=str(ROOT)))
    for name, value in (("PYTHONPATH", str(site)), ("ATOM_DISABLE_CORE_COMPILE", "1"), ("HF_HUB_OFFLINE", "1"),
                        ("WANDB_MODE", "disabled"), ("TOKENIZERS_PARALLELISM", "false"), ("OMP_NUM_THREADS", "2"),
                        ("MKL_NUM_THREADS", "2")):
        monkeypatch.setenv(name, value)
    pool = [{"id": f"golongrl-{i:05d}", "messages": [{"role": "user", "content": "word " * words}],
             "meta": {"prompt_tokens": words + 10}} for i, words in enumerate((20, 60))]
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    code = tsp.main(["--out", str(tmp_path / "out"), "--layers", "1,2", "--pool", str(tmp_path / "pool.jsonl"),
                     "--prompt-tokens", "100", "--answers", ANSWERS, "--arms", "dense,mw,control", "--lengths", "40,80,90",
                     "--mw", str(tmp_path / "base"),
                     "--set", "chunked_training.chunk_size=16", "--set", "chunked_training.bucket_size=16",
                     "--set", "dms.window_size=4", "--set", "dms.paged_attention_block_size=1",
                     "--set", f"rl.base_model={tmp_path / 'base'}"])
    out = capsys.readouterr().out
    assert code == 0 and "STEP PROFILE DONE" in out, out[-3000:]
    for arm in ("dense", "mw", "control"):
        for n in (40, 80):
            assert f"STEP {arm} length {n} layers 2 PASS" in out
        assert re.search(rf"INFO {arm} +[-\d.]+ \( *[-\d]+\) +[-\d.]+ \( *[-\d]+\) +[-\dnan]+", out), out[-2000:]
    assert "length 40: prompt" in out and "(pool golongrl-00000)" in out and "(pool golongrl-00001)" in out
    assert "length 90" not in out  # the same prompt as length 80
    # each run's compression: the control's memory evicts nothing, the student's does
    assert re.search(r"INFO STEP control length 80 layers 2 on \S+: step walls .* eval-rule reads 1\.0000 ", out), out[-3000:]
    assert re.search(r"INFO STEP mw length 80 layers 2 on \S+: step walls .* eval-rule reads 0\.\d+ ", out), out[-3000:]
    # the reverse pass took the sweep's keep decisions
    assert re.search(r"INFO STEP mw length 80 layers 2 .* keep mismatches 0$", out, flags=re.M), out[-3000:]
    result = json.loads((tmp_path / "out" / "len-80" / "control-L1" / "result.json").read_text())
    assert result["steps"] == 2 and len(result["step_wall_s"]) == 2


@pytest.mark.slow
@pytest.mark.parametrize("census", [False, True])
def test_the_whole_model_sweep_times_an_unprofiled_step_beyond_the_native_positions(tmp_path, monkeypatch, capsys, census):
    """--lengths with one layer count: two steps per run, none profiled (--census: three, the third
    profiled); the peak and step-time tables. A row beyond the model's native positions trains
    under YaRN, and a dense row above the tree budget with the budget raised to it."""
    pytest.importorskip("transformers")
    try:
        _tiny_base(tmp_path / "base", positions=64)
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer not in the HF cache")
    import train_step_profile as tsp

    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE.format(root=str(ROOT)))
    for name, value in (("PYTHONPATH", str(site)), ("ATOM_DISABLE_CORE_COMPILE", "1"), ("HF_HUB_OFFLINE", "1"),
                        ("WANDB_MODE", "disabled"), ("TOKENIZERS_PARALLELISM", "false"), ("OMP_NUM_THREADS", "2"),
                        ("MKL_NUM_THREADS", "2")):
        monkeypatch.setenv(name, value)
    pool = [{"id": f"golongrl-{i:05d}", "messages": [{"role": "user", "content": "word " * words}],
             "meta": {"prompt_tokens": words + 10}} for i, words in enumerate((20, 60))]
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    code = tsp.main(["--out", str(tmp_path / "out"), "--layers", "2", "--pool", str(tmp_path / "pool.jsonl"),
                     "--answers", ANSWERS, "--arms", "dense,mw", "--lengths", "40,80", "--mw", str(tmp_path / "base"),
                     "--set", "chunked_training.chunk_size=16", "--set", "chunked_training.bucket_size=16",
                     "--set", "dms.window_size=4", "--set", "dms.paged_attention_block_size=1",
                     "--set", f"rl.base_model={tmp_path / 'base'}"] + (["--census"] if census else []))
    out = capsys.readouterr().out
    assert code == 0 and "STEP PROFILE DONE" in out, out[-3000:]
    assert re.search(r"INFO group length 40: .* rows padded to \d+; layers", out), out[-3000:]
    assert re.search(r"INFO group length 80: .* rows padded to \d+ \(YaRN 2 over 64 positions\); layers", out), out[-3000:]
    for arm in ("dense", "mw"):
        for n in (40, 80):
            assert f"STEP {arm} length {n} layers 2" in out and f"length {n} layers 2 FAIL" not in out, out[-3000:]
    for title in ("memory sweep at 2 layers: peak allocated", "time sweep at 2 layers: step wall"):
        table = out[out.index(f"INFO {title}"):]
        for arm in ("dense", "mw"):
            assert re.search(rf"INFO {arm} +[\d.]+ \( *\d+\) +[\d.]+ \( *\d+\) +[-\dnan]+", table), table
    short, long = (yaml.safe_load((tmp_path / "out" / f"len-{n}" / "dense-L2" / "config.yaml").read_text()) for n in (40, 80))
    assert "rope_scaling" not in short["model"] and short["rl"].get("rope_factor") is None
    rows = long["data"]["max_length"]
    assert rows > 64 and long["chunked_training"]["tree_token_budget"] == 262144
    assert long["model"]["rope_scaling"] == {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 64}
    result = json.loads((tmp_path / "out" / "len-80" / "mw-L2" / "result.json").read_text())
    if census:  # on CPU the profiled step's device seconds, no allocator census
        assert result["steps"] == 3 and result["profiled_step"] == 3 and len(result["step_wall_s"]) == 3
        assert result["breakdown"] is not None and result["peak_census"] is None
        assert "INFO measured at 2 layers: device seconds of the profiled step" in out, out[-3000:]
    else:
        assert result["steps"] == 2 and result["profiled_step"] == 0 and len(result["step_wall_s"]) == 2
        assert result["breakdown"] is None and "INFO measured at" not in out


@pytest.mark.slow
def test_the_memagent_arm_sweeps_its_turn_groups_on_cpu(tmp_path, monkeypatch, capsys):
    """--arms memagent: per length the pool prompt as the arm's conversations, a row per turn per
    conversation in turn groups, every turn group of the prompt in one optimizer step, two steps;
    the rows within the arm's limit and under no RoPE scaling though the prompt is beyond the
    model's native positions; the peak and step-time tables over a step's tokens."""
    pytest.importorskip("transformers")
    try:
        _tiny_base(tmp_path / "base", positions=512)
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer not in the HF cache")
    import rl_data
    import rl_memagent as ma
    import train_step_profile as tsp
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tmp_path / "base")
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE.format(root=str(ROOT)))
    for name, value in (("PYTHONPATH", str(site)), ("ATOM_DISABLE_CORE_COMPILE", "1"), ("HF_HUB_OFFLINE", "1"),
                        ("WANDB_MODE", "disabled"), ("TOKENIZERS_PARALLELISM", "false"), ("OMP_NUM_THREADS", "2"),
                        ("MKL_NUM_THREADS", "2")):
        monkeypatch.setenv(name, value)
    pool, contexts = [], {}
    for i, (limit, items) in enumerate(((300, 25), (900, 80))):
        content = " ".join(f"entry {k} holds {k * k % 97}." for k in range(items)) + " Which entry holds the most?"
        messages = [{"role": "user", "content": content}]
        size = len(rl_data.prompt_ids(tokenizer, messages))
        assert size <= limit and (i == 0 or size > 512), size
        contexts[limit] = len(tokenizer.encode(content, add_special_tokens=False))
        pool.append({"id": f"golongrl-{i:05d}", "source": "mrcr", "messages": messages, "meta": {"prompt_tokens": size}})
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    sizes = ["--set", "chunked_training.chunk_size=16", "--set", "chunked_training.bucket_size=16", "--set", "dms.window_size=4",
             "--set", "dms.paged_attention_block_size=1",
             "--set", f"rl.base_model={tmp_path / 'base'}", "--set", "rl.max_tokens=12", "--set", "memagent.chunk=64",
             "--set", "memagent.memory=8", "--set", "memagent.problem=32", "--set", "memagent.turn_max_tokens=8",
             "--set", "memagent.max_model_len=1024"]
    common = ["--pool", str(tmp_path / "pool.jsonl"), "--answers", ANSWERS, "--layers", "2", *sizes]
    code = tsp.main(["--out", str(tmp_path / "out"), "--arms", "memagent", "--lengths", "300,900", *common])
    out = capsys.readouterr().out
    assert code == 0 and "STEP PROFILE DONE" in out, out[-3000:]
    answers = [int(x) for x in ANSWERS.split(",")]
    step_tokens = {}
    for n in (300, 900):
        assert f"STEP memagent length {n} layers 2 PASS" in out, out[-3000:]
        groups = -(-contexts[n] // 64) + 1  # a memory turn per chunk of the context, then the final turn
        assert f"INFO group length {n}: prompt {pool[n == 900]['meta']['prompt_tokens']} tokens (pool golongrl-0000{int(n == 900)}), " \
               f"{groups} turn groups of 16 rows a step (" in out, out[-3000:]
        rows = [json.loads(line) for line in open(tmp_path / "out" / f"len-{n}" / "rows" / "rows.jsonl")]
        assert len(rows) == 2 * groups * 16
        step = rows[:groups * 16]
        assert [r["id"] for r in step] == [f"g0#{j}@{t}" for t in range(groups) for j in range(16)]
        assert [r["token_ids"] for r in rows[groups * 16:]] == [r["token_ids"] for r in step]  # the second step's shapes
        for k, r in enumerate(step):
            t, j = divmod(k, 16)
            completion = len(r["token_ids"]) - r["completion_start"]
            # a memory turn writes the memory's cap; the final turn the conversation's answer within its budget
            assert completion == (8 if t < groups - 1 else min(answers[j], 12)), (t, j, completion)
            assert len(r["token_ids"]) <= 512 < 1024  # the arm's row limit, and the model's native positions
            text = tokenizer.decode(r["token_ids"][:r["completion_start"]])
            assert ("Updated memory:" in text) == (t < groups - 1) and ("No previous memory" in text) == (t == 0)
            if 0 < t < groups - 1:  # the memory the turn reads is what the conversation's turn before wrote
                before = step[k - 16]
                assert tokenizer.decode(before["token_ids"][before["completion_start"]:]) in text
        step_tokens[n] = sum(len(r["token_ids"]) for r in step)
        cfg = yaml.safe_load((tmp_path / "out" / f"len-{n}" / "memagent-L2" / "config.yaml").read_text())
        assert "rope_scaling" not in cfg["model"] and cfg["rl"]["rope_factor"] is None
        assert cfg["rl"]["groups"] == 2 * groups and cfg["rl"]["global_batch"] == 16 * groups
        assert cfg["data"]["max_length"] % 16 == 0 and max(len(r["token_ids"]) for r in step) <= cfg["data"]["max_length"] < 512
        assert cfg["chunked_training"]["tree_token_budget"] == 262144
        # the arm's config stage on the same rows: a micro-batch per turn group
        staged = tmp_path / f"staged-{n}.yaml"
        assert ma.main(["config", "--config", str(tmp_path / "out" / f"len-{n}" / "memagent-L2" / "config.yaml"), "--iter-dir",
                        str(tmp_path / "out" / f"len-{n}" / "rows"), "--iteration", "0", "--gpus", "1", "--out", str(staged)]) == 0
        staged = yaml.safe_load(staged.read_text())
        assert staged["hf_trainer"]["gradient_accumulation_steps"] == 2 * groups and staged["data"]["train_samples"] == len(rows)
        result = json.loads((tmp_path / "out" / f"len-{n}" / "memagent-L2" / "result.json").read_text())
        assert result["steps"] == 2 and len(result["step_wall_s"]) == 2 and result["breakdown"] is None
    for title in ("memory sweep at 2 layers: peak allocated", "time sweep at 2 layers: step wall"):
        table = out[out.index(f"INFO {title}"):]
        assert re.search(rf"INFO group tokens +{step_tokens[300]} +{step_tokens[900]} ", table), table
        assert re.search(r"INFO memagent +[\d.]+ \( *\d+\) +[\d.]+ \( *\d+\) +[-\dnan]+", table), table
    # its rows are its own: no other arm beside it, the sweep only
    for extra in (["--arms", "dense,memagent", "--lengths", "300"], ["--arms", "memagent"]):
        with pytest.raises(SystemExit, match="FATAL the memagent arm"):
            tsp.main(["--out", str(tmp_path / "none"), *common, *extra])


def test_the_run_config_beyond_the_native_positions_and_the_tree_budget(tmp_path):
    import train_step_profile as tsp

    assert [tsp.yarn_factor(n, 262144) for n in (262144, 262145, 524288, 524289, 1048576)] == [None, 2.0, 2.0, 4.0, 4.0]
    with pytest.raises(SystemExit, match="beyond YaRN 4"):
        tsp.yarn_factor(1048577, 262144)
    dense, mw = tsp.arm_config("dense", []), tsp.arm_config("mw", [])
    run = tsp.run_config(dense, tmp_path, "/m", 262144, 16384, tmp_path, native=262144)
    assert "rope_scaling" not in run["model"] and run["chunked_training"]["tree_token_budget"] == 262144
    assert run["rl"]["sampler"] == dense["rl"]["sampler"]
    run = tsp.run_config(dense, tmp_path, "/m", 1048576, 16384, tmp_path, native=262144)
    assert run["chunked_training"]["tree_token_budget"] == 1048576 and run["rl"]["rope_factor"] == 4.0
    assert run["model"]["rope_scaling"] == {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}
    import rl_rollout as rr

    assert rr.rl_settings(run)["rope_factor"] == 4.0  # the loop's own checks
    run = tsp.run_config(mw, tmp_path, "/m", 524288, 16384, tmp_path, native=262144)
    assert run["rl"]["rope_factor"] == 2.0 and not run["chunked_training"].get("tree_token_budget")
    assert rr.rl_settings(run)["rope_factor"] == 2.0
    assert dense["chunked_training"]["tree_token_budget"] == 262144 and "rope_scaling" not in dense["model"]  # untouched


def test_the_whole_model_tables_mark_a_run_out_of_memory():
    import train_step_profile as tsp

    def run(peak, wall):
        return {"peak_allocated_gib": [0.0, peak], "steps": 2, "step_wall_s": [9.0, wall], "device": "cpu", "logs": {}}

    results = {("dense", 10, 36): run(1.0, 2.0), ("mw", 10, 36): run(1.0, 3.0), ("mw", 20, 36): run(2.0, 5.0)}
    lines = tsp.sweep_lines(results, ["dense", "mw"], {10: 2**20, 20: 2**21}, [36], {("dense", 20, 36)})
    assert lines[-8] == "INFO memory sweep at 36 layers: peak allocated, GiB (B per group token)"
    assert lines[-6].split() == ["INFO", "dense", "1.000", "(", "1024)", "OOM", "nan"]
    assert lines[-5].split() == ["INFO", "mw", "1.000", "(", "1024)", "2.000", "(", "1024)", "1024"]
    assert lines[-4] == "INFO time sweep at 36 layers: step wall, s (us per group token)"
    assert lines[-1].split() == ["INFO", "mw", "3.000", "(", "3)", "5.000", "(", "2)", "2"]
    assert tsp.run_env({"chunked_training": {}}, 1, 2, profiled=False) == {"ATOM_TORCH_PROFILE_STEP": "0"}


def test_the_tile_census_line():
    """The hard-dead tile census's INFO line: shares per tile shape and of the carried key reads;
    none for a run without tiled attention."""
    import train_step_profile as tsp

    counts = {"forward tiles": 200, "forward dead tiles": 50, "forward carried key reads": 1000,
              "forward carried dead key reads": 300, "key side tiles": 400, "key side dead tiles": 20,
              "key side carried key reads": 4000, "key side carried dead key reads": 1200}
    assert tsp.census_line("sw layers 4", counts) == (
        "INFO TILE CENSUS sw layers 4 (first step, hard table): forward tiles 25.00% dead of 200; "
        "key side tiles 5.00% dead of 400; carried key reads 30.00% hard-masked of 1,000")
    assert tsp.census_line("dense layers 4", {}) is None


def test_the_peak_census_per_decoder_layer():
    import train_step_profile as tsp

    results = {("mw", 2): {"peak_census": [["atom/a.py:1 f", 3.0], ["other", 1.0]]},
               ("mw", 4): {"peak_census": [["atom/a.py:1 f", 5.0], ["other", 1.02], ["atom/b.py:2 g", 0.4]]},
               ("dense", 2): {"peak_census": None}}
    lines = tsp.census_lines(results, [2, 4])
    assert lines[0] == "INFO peak census mw L2: atom/a.py:1 f 3.00; other 1.00"
    assert lines[-1] == "INFO peak census mw per decoder layer: atom/a.py:1 f 1.00; atom/b.py:2 g 0.20"


def test_the_sweep_names_the_census_sites_that_grow_with_the_prompt():
    import train_step_profile as tsp

    def run(peak, carry):
        return {"peak_allocated_gib": [peak], "steps": 1, "step_wall_s": [1.0], "device": "cpu", "logs": {},
                "peak_census": [["atom/a.py:1 carry", carry], ["atom/b.py:2 chunk", 0.5 * peak]]}

    # per layer the carry site holds 1 GiB at 1000 tokens and 3 GiB at 2**20 + 1000: 2048 B per token
    results = {("sw", 10, 1): run(1.0, 1.0), ("sw", 10, 2): run(2.0, 2.0),
               ("sw", 20, 1): run(1.0, 1.0), ("sw", 20, 2): run(2.0, 4.0)}
    lines = tsp.sweep_lines(results, ["sw"], {10: 1000, 20: 2**20 + 1000}, [1, 2])
    assert lines[-1] == "INFO peak census sw B per group token per decoder layer: atom/a.py:1 carry 2048"


def test_the_whole_model_census_names_the_sites_at_each_prompt_and_their_growth():
    """--census at one layer count: the peak and wall tables read the timed step before the profiled
    one; per prompt the profiled step's device seconds and its census; per arm each site's growth
    per group token per decoder layer from the shortest prompt to the longest."""
    import train_step_profile as tsp

    from atom.extend_profile import BREAKDOWN_COLUMNS, BREAKDOWN_ROWS

    def run(carry, wall):
        return {"steps": 3, "profiled_step": 3, "step_wall_s": [9.0, wall, 99.0], "peak_allocated_gib": [5.0, 6.0, 6.5],
                "peak_reserved_gib": 7.0, "census_events": 10, "device": "cpu", "logs": {},
                "breakdown": {"table": {r: dict.fromkeys(BREAKDOWN_COLUMNS, 0.5) for r in BREAKDOWN_ROWS}, "busy_s": 4.0},
                "peak_census": [["(all live at the census)", 2.0 + carry], ["atom/a.py:1 carry", carry],
                                ["(before the step)", 2.0]]}

    # 36 layers: the carry site holds 36 GiB at 1000 tokens and 72 GiB at 2**20 + 1000: 1024 B per token per layer
    results = {("mw", 10, 36): run(36.0, 2.0), ("mw", 20, 36): run(72.0, 4.0)}
    lines = tsp.whole_model_lines(results, ["mw"], {10: 1000, 20: 2**20 + 1000}, 36)
    text = "\n".join(lines)
    assert re.search(r"memory sweep at 36 layers.*\n.*\nINFO mw +6\.000 \( *\d+\) +6\.000 ", text), text
    assert re.search(r"time sweep at 36 layers.*\n.*\nINFO mw +2\.000 \( *\d+\) +4\.000 ", text), text
    assert "INFO measured at 36 layers: device seconds of the profiled step" in text and "mw 10" in text
    assert ("INFO peak census mw length 10 L36 (step peak 6.50 GiB, 10 trace entries): (all live at the census) 38.00; "
            "atom/a.py:1 carry 36.00; (before the step) 2.00") in lines
    assert lines[-1] == ("INFO peak census mw B per group token per decoder layer (36 layers, length 10 to 20): "
                         "(all live at the census) 1024; atom/a.py:1 carry 1024")
    with pytest.raises(SystemExit, match="FATAL --census"):
        tsp.main(["--out", "unused", "--layers", "8,16", "--lengths", "40", "--census"])


def test_overrides_and_the_run_config(tmp_path):
    import rl_rollout as rr
    import train_step_profile as tsp

    cfg = tsp.arm_config("mw", ["chunked_training.chunk_size=16", "rl.base_model=/m", "dms.tau=0.5"])
    assert (cfg["chunked_training"]["chunk_size"], cfg["rl"]["base_model"], cfg["dms"]["tau"]) == (16, "/m", 0.5)
    run = tsp.run_config(cfg, tmp_path / "L2", "/m", 172032, 16384, tmp_path)
    rl = rr.rl_settings(run)  # the loop's own checks
    assert (rl["groups"], rl["global_batch"], rl["max_model_len"], run["data"]["max_length"]) == (3, 16, 172032, 172032)
    assert run["model"]["name"] == str(tmp_path / "L2")
    assert run["experiment"]["profile_json"] == str(tmp_path / "profile.json")
    assert cfg["rl"]["groups"] == 128  # the arm's config untouched


def test_a_dense_group_above_the_tree_budget_runs_the_core_eager():
    import train_step_profile as tsp

    dense, student = {"chunked_training": {"tree_token_budget": 100}}, {"chunked_training": {}}
    assert tsp.run_env(dense, 100, 2) == {"ATOM_TORCH_PROFILE_STEP": "2"} == tsp.run_env(student, 101, 2)
    assert tsp.run_env(dense, 101, 3) == {"ATOM_TORCH_PROFILE_STEP": "3", "ATOM_DISABLE_CORE_COMPILE": "1"}


def test_a_written_memory_steps_over_text_that_does_not_encode_back():
    """_written_memory: the tokens at the offset when their text encodes back to them (the first
    shift), else the first stretch further on that does, and FATAL when the context has none."""
    import numpy as np
    import train_step_profile as tsp

    class Tokens:  # a token is a letter, token 27 a space: a stretch of spaces has no text once stripped
        def decode(self, ids):
            return "".join(" " if i == 27 else chr(96 + i) for i in ids)

        def encode(self, text, add_special_tokens=False):
            return [27 if c == " " else ord(c) - 96 for c in text]

    clean = np.array([1 + i % 20 for i in range(400)])
    assert tsp._written_memory(Tokens(), clean, 8, 37) == clean[37:45].tolist()
    broken = clean.copy()
    broken[30:140] = 27  # nothing to write from 30 to 140: past every shift of the offset
    assert tsp._written_memory(Tokens(), broken, 8, 37) == broken[140:148].tolist()
    with pytest.raises(SystemExit, match="FATAL no 8 tokens"):
        tsp._written_memory(Tokens(), np.full(64, 27), 8, 0)

