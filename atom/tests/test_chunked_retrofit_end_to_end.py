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
"""The retrofit continued at 160K on CPU from its real configs with only the sizes shrunk: the
rows (configs/qwen3_4b_retrofit_rows_160k.yaml: the base model's own answer to each of the
pool's last prompts, sampled and written by scripts/rl_rollout.py sample and rows), then per
arm (configs/qwen3_4b_{mw_c163840_law_gate,sw_c163840_law}.yaml) the training entry point
through the tokenizer stage and the collator, from the tiny phase-1 student: the loss is the KL
to the dense model, the hinge's target moves from the scheduled ratio to the reads law, a
resumed run continues, and the extracted student is the start's base with a moved eviction
policy."""
import json
from pathlib import Path

import pytest
import torch
import yaml

from test_golongrl_end_to_end import ROOT, TOKENIZER, _models, _pool, _run, _stage

CONFIGS = {"mw": "qwen3_4b_mw_c163840_law_gate.yaml", "sw": "qwen3_4b_sw_c163840_law.yaml"}
PROMPTS, FIRST = 4, 1  # the last four of the pool's five rows


def _rows(tmp_path: Path, base: Path) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / "qwen3_4b_retrofit_rows_160k.yaml").read_text())
    cfg["model"]["name"] = str(base)
    cfg["dms"].update(window_size=16, paged_attention_block_size=8)
    cfg["chunked_training"].update(chunk_size=64, shared_prompt_groups=4, tree_token_budget=512, bucket_size=64)
    cfg["data"].update(max_length=512)
    rl = cfg["rl"]
    assert rl["samples_per_prompt"] == 1
    rl.update(groups=2, prompts_per_round=2, max_rounds=PROMPTS // 2, min_groups=2, max_tokens=24, max_model_len=512,
              max_input_tokens=480, global_batch=2, pool_subset=6, first_prompt=FIRST, sampler="atom",
              sample_groups_per_batch=2, sampler_cuda_graph=False, base_model=str(base),
              rows=str(tmp_path / "rows" / "rows.jsonl"))
    rl["pool"] = str(_pool(tmp_path, rl))
    config = tmp_path / "config-rows.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    model, it = tmp_path / "export-rows", tmp_path / "iter-rows"
    assert _stage(tmp_path, ["export", "--config", str(config), "--model", str(base), "--out", str(model)])[0] == 0
    for rnd in range(PROMPTS // 2):
        assert _stage(tmp_path, ["sample", "--config", str(config), "--model", str(model), "--iter-dir", str(it),
                                 "--cursor", str(FIRST), "--round", str(rnd), "--dtype", "float32"])[0] == 0
    code, out = _stage(tmp_path, ["rows", "--config", str(config), "--iter-dir", str(it), "--cursor", str(FIRST),
                                  "--out", rl["rows"]])
    assert code == 0 and f"ROWS DONE rows={PROMPTS} prompts {FIRST}..{FIRST + PROMPTS - 1}" in out, out
    rows = [json.loads(line) for line in Path(rl["rows"]).read_text().splitlines()]
    pool = [json.loads(line) for line in Path(rl["pool"]).read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"{p['id']}#0" for p in pool[FIRST:]]
    assert all(0 < r["completion_start"] < len(r["token_ids"]) <= 512 for r in rows)
    return Path(rl["rows"])


def _config(tmp_path: Path, arm: str, start: Path, rows: Path, steps: int, accumulate: int = 2, tag: str = "") -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / CONFIGS[arm]).read_text())
    rl = yaml.safe_load((ROOT / "configs" / f"qwen3_4b_rl_{arm}_160k.yaml").read_text())
    # the 32k student, the extend stage's policy and law
    assert cfg["chunked_training"]["retrofit"] and cfg["model"]["tokenizer_name"] == TOKENIZER
    assert {k: v for k, v in cfg["dms"].items() if k != "final_step"} == {k: v for k, v in rl["dms"].items() if k != "final_step"}
    assert cfg["chunked_training"]["reads_law_exponent"] == rl["chunked_training"]["reads_law_exponent"]
    assert cfg["chunked_training"]["reads_law_ramp_steps"] == cfg["dms"]["final_step"] == 448
    assert cfg["data"]["rollout_rows"] == yaml.safe_load(
        (ROOT / "configs" / "qwen3_4b_retrofit_rows_160k.yaml").read_text())["rl"]["rows"]
    cfg["model"]["name"] = str(start)
    cfg["dms"].update(window_size=16, paged_attention_block_size=8)
    # rows longer than the anchor, the law reached at the third step
    cfg["chunked_training"].update(chunk_size=64, bucket_size=64, epsilon=0.3, reads_law_anchor=128,
                                   reads_law_ramp_steps=2)
    cfg["data"].update(max_length=512, train_samples=PROMPTS, rollout_rows=str(rows))
    hf = cfg["hf_trainer"]
    for key in ("fsdp", "fsdp_config", "lr_scheduler_kwargs"):
        hf.pop(key)
    hf.update(output_dir=str(tmp_path / f"out-{arm}{tag}"), use_cpu=True, bf16=False, gradient_accumulation_steps=accumulate,
              learning_rate=1e-2, warmup_steps=0, lr_scheduler_type="constant", max_steps=steps, save_steps=2,
              fsdp_config={"activation_checkpointing": True, "transformer_layer_cls_to_wrap": ["Qwen3DecoderLayerAtom"]})
    path = tmp_path / f"config-{arm}{tag}-{steps}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _train(tmp_path: Path, config: Path) -> None:
    _run(tmp_path, "import atom.training.data as d\nfrom pathlib import Path\n"
                   f"d._get_module_dir = lambda: Path({str(tmp_path / 'module')!r})\n"
                   "from models.qwen3.train import main\n"
                   f"sys.argv = ['train', '--config', {str(config)!r}, '--prepare-dataset-only']; main()\n"
                   f"sys.argv = ['train', '--config', {str(config)!r}]; main()\n")


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_the_retrofit_trains_the_policy_alone_on_the_sampled_rows(tmp_path, arm):
    pytest.importorskip("pyarrow")
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{TOKENIZER} tokenizer unavailable: {e}")
    models = _models(tmp_path)
    start = models[arm]
    rows = _rows(tmp_path, models["dense"])
    output_dir = tmp_path / f"out-{arm}"
    _train(tmp_path, _config(tmp_path, arm, start, rows, 2))
    _train(tmp_path, _config(tmp_path, arm, start, rows, 4))  # resumes from checkpoint-2
    history = json.loads((output_dir / "checkpoint-4" / "trainer_state.json").read_text())["log_history"]
    steps = {h["step"]: h for h in history if "gl_distil_loss" in h}
    assert sorted(steps) == [1, 2, 3, 4], sorted(steps)
    first, last = steps[1], steps[4]
    assert all(h["gl_dms_target_cr"] == pytest.approx(4.0) and h["gl_distil_loss"] > 0 for h in steps.values()), steps
    # the scheduled ratio at every length first, then the reads law (the rows are longer than the anchor)
    assert first["gl_dms_row_target_cr"] == pytest.approx(4.0), first
    assert steps[2]["gl_dms_row_target_cr"] > 4.0 and last["gl_dms_row_target_cr"] > steps[2]["gl_dms_row_target_cr"], steps
    assert last["gl_dms_row_target_cr"] == pytest.approx(steps[3]["gl_dms_row_target_cr"], rel=0.2)
    assert all(h["gl_dms_exact_keep_mismatch"] == 0 for h in steps.values())

    student = tmp_path / f"continued-{arm}"
    _run(tmp_path, "import runpy\n"
                   f"sys.argv = ['extract', '--config', {str(tmp_path / f'config-{arm}-4.yaml')!r}, '--checkpoint', "
                   f"{str(output_dir / 'checkpoint-4')!r}, '--output', {str(student)!r}]\n"
                   "runpy.run_module('models.qwen3.extract', run_name='__main__')\n")
    from safetensors.torch import load_file

    def weights(directory):
        out = {}
        for shard in sorted(directory.glob("*.safetensors")):
            out.update(load_file(str(shard)))
        return out

    trained, begun = weights(student), weights(start)
    assert trained.keys() >= begun.keys()
    moved = [k for k in begun if not torch.equal(begun[k].float(), trained[k].float())]
    assert moved and all("dms_" in k for k in moved), moved[:5]
    assert any("dms_proj_alpha" in k for k in moved) and (arm == "mw") == any("qk_scorer" in k for k in moved), moved
