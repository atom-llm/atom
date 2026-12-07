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
"""Two updates of the GoLongRL loop per arm (dense, RefMem, one-shot) on CPU through the
stages of the staged loop (scripts/rl_loop.sh staged), from the real configs
(configs/qwen3_4b_rl_*_160k.yaml) with only the sizes shrunk: export (the start; then the
full fine-tuning checkpoint), the repo's sampler in rounds until rl.groups groups whose
rewards differ are in hand, build (GoLongRL's rewards on Kwai-Klear/GoLongRL rows, GOLONGRL_DATA's parquet shards or
synthetic shards in their schema, the prompts shortened, the Qwen3-4B-Thinking-2507
tokenizer), config, the training entry
point (full fine-tuning; the dense arm's tree step, the compressed arms' chunked group
step), the resume of the second update and the export of a loadable student. The first
update's trainer log-probabilities are the sampler's, its learning rate zero (the
warmup), the second's not."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = "Qwen/Qwen3-4B-Thinking-2507"
DATA = Path(os.environ.get("GOLONGRL_DATA", "/nonexistent"))  # the release's parquet shards, if given
TINY = Path(os.environ.get("GOLONGRL_TINY_DIR", "/nonexistent"))  # tiny4b / student-mw / student-sw, if given
PREAMBLE = (
    "import sys\n"
    "import torch\n"
    "import atom.attention as attention_module, atom.chunked_training as chunked_module\n"
    "import models.qwen3.modeling_qwen3_atom as qwen3_module\n"
    "import atom.training.engine  # before torch.compile is replaced below\n"
    "from utils import eager_flex_attention\n"
    "from test_prefill_and_generate import fake_flash_attn_with_kvcache\n"
    "attention_module.flex_attention = chunked_module.flex_attention = eager_flex_attention\n"
    "attention_module.flash_attn_with_kvcache = fake_flash_attn_with_kvcache\n"
    "torch.compile = lambda fn=None, **_k: fn\n"
    "for n in ('prepare_attention_input', 'post_process_attention_output'):\n"
    "    setattr(qwen3_module, n, getattr(qwen3_module, n)._torchdynamo_orig_callable)\n"
    "sys.path.insert(0, 'scripts')\n"
)
# GoLongRL's reward plus the parity of the answer's first token: random answers score 0 under
# the rule rewards, so the parity gives groups whose rewards differ
REWARD = (
    "import atom.third_party.golongrl.rewards as golongrl_rewards\n"
    "real = golongrl_rewards.compute_score\n"
    "import rl_rollout\n"
    "golongrl_reward = rl_rollout.golongrl_reward\n"
    "rl_rollout.golongrl_reward = lambda smp, r: (golongrl_reward(smp, r)[0] + smp['completion_ids'][0] % 2, 'test')\n"
)


def _run(tmp_path: Path, code: str) -> str:
    env = {**os.environ, "HF_DATASETS_CACHE": str(tmp_path / "hf_datasets"), "WANDB_MODE": "disabled",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    run = subprocess.run([sys.executable, "-c", PREAMBLE + code], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=3600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-6000:]
    return run.stdout


def _stage(tmp_path: Path, argv: list, prefix: str = "") -> tuple[int, str]:
    out = _run(tmp_path, prefix + f"import rl_rollout\nprint('EXIT', rl_rollout.main({argv!r}))\n")
    return int(out.rsplit("EXIT", 1)[1].split()[0]), out


def _bf16_exact(directory: Path) -> Path:
    """The model's weights rounded to bf16 in place: the sampler's bf16 export of the start
    is then the trainer's start exactly."""
    from safetensors.torch import load_file, save_file

    for shard in directory.glob("*.safetensors"):
        save_file({k: v.to(torch.bfloat16).to(v.dtype) for k, v in load_file(str(shard)).items()}, str(shard),
                  metadata={"format": "pt"})
    return directory


def _models(tmp_path: Path) -> dict:
    """The dense start (the base model's config, shrunk) and the tiny phase-1 students."""
    if TINY.is_dir():
        import shutil

        out = {}
        for arm, name in (("dense", "tiny4b"), ("mw", "student-mw"), ("sw", "student-sw")):
            shutil.copytree(TINY / name, tmp_path / name)
            out[arm] = _bf16_exact(tmp_path / name)
        return out
    from huggingface_hub import hf_hub_download
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from models.qwen3.configuration_qwen3_atom import Qwen3ConfigAtom
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    real = json.loads(Path(hf_hub_download(TOKENIZER, "config.json")).read_text())
    real.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                head_dim=16, max_window_layers=2)
    for key in ("architectures", "transformers_version", "torch_dtype"):
        real.pop(key, None)
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(**real)).save_pretrained(tmp_path / "base")
    paths = {"dense": _bf16_exact(tmp_path / "base")}
    common = dict( dms_window_size=16, dms_paged_attention_block_size=8, dms_tau=0.1,
                  dms_memory_reads_loss_weight=1.0, dms_memory_reads_hinge=True, dms_compression_hinge_enabled=False)
    for arm, policy in (("mw", dict(dms_multi_window_enabled=True, dms_multi_window_scorer="qk", dms_multi_window_key_gate=True,
                                    dms_multi_window_initial_alpha_bias=0.3)),
                        ("sw", dict(dms_multi_window_enabled=False))):
        torch.manual_seed(1)
        model = Qwen3ForCausalLMAtom(Qwen3ConfigAtom(**real, **common, **policy))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "dms_multi_window_qk_scorer" in name:
                    p.normal_(0.0, 0.3)
                elif "dms_proj_alpha.weight" in name:
                    p.normal_(0.0, 0.03 if arm == "mw" else 0.3)
                p.copy_(p.to(torch.bfloat16).float())
        model.save_pretrained(tmp_path / f"student-{arm}")
        paths[arm] = tmp_path / f"student-{arm}"
    return paths


def _synthetic_shards(tmp_path: Path) -> Path:
    """Two parquet shards in the release's schema (data_source, prompt, ability, reward_model,
    extra_info), two rows of each data source whose scorer needs no optional package."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for source, label, mode in (("EM", "seven", "EM"), ("selection", "The correct answer is (B)", "selection"),
                                ("multitableqa_pretraining", '{"data": [["seven"]]}', "multitableqa_pretraining"),
                                ("longbench_pro", "seven", "T3.2 Single-Hop Fact QA")):
        for k in range(2):
            gold = {"doc_ids": [label], "golden_label": label, "summary": "English"}
            rows.append({"data_source": source, "ability": "long_context",
                         "prompt": [{"role": "user", "content": f"Record {k} of {source}: the code is seven. " * 40
                                     + "What is the code?"}],
                         "reward_model": {"ground_truth": gold, "style": "rule"},
                         "extra_info": {"reward_mode": mode, "split": "train", "index": k}})
    out = tmp_path / "golongrl-data"
    out.mkdir()
    for i in range(2):
        pq.write_table(pa.Table.from_pylist(rows[i::2]), str(out / f"train-{i:05d}-of-00002.parquet"))
    return out


def _pool(tmp_path: Path, rl: dict) -> Path:
    """One row per data source and two more, the user turn cut to its head and tail."""
    import pyarrow.parquet as pq

    rows, sources = [], {}
    for path in sorted((DATA if DATA.is_dir() else _synthetic_shards(tmp_path)).glob("*.parquet")):
        for r in pq.read_table(path).to_pylist():
            if sources.get(r["data_source"], 0) < (2 if r["data_source"] == "longbench_pro" else 1):
                sources[r["data_source"]] = sources.get(r["data_source"], 0) + 1
                text = r["prompt"][-1]["content"]
                messages = [*r["prompt"][:-1], {"role": "user", "content": text[:300] + "\n...\n" + text[-300:]}]
                rows.append({"id": f"row{len(rows)}", "source": r["data_source"], "messages": messages,
                             "meta": {"ground_truth": r["reward_model"]["ground_truth"], "extra_info": r["extra_info"],
                                      "ability": r["ability"], "prompt_tokens": 0}})
        if len(rows) >= 6:
            break
    pool = tmp_path / "pool" / "pool.jsonl"
    pool.parent.mkdir()
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (pool.parent / "pool-meta.json").write_text(json.dumps({"block": None, "subset": rl["pool_subset"],
                                                            "max_prompt_tokens": rl["max_input_tokens"]}))
    return pool


def _config(tmp_path: Path, arm: str, start: Path) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / f"qwen3_4b_rl_{arm}_160k.yaml").read_text())
    cfg["model"]["name"] = str(start)
    cfg["dms"].update(window_size=16, paged_attention_block_size=8, final_step=2)
    ct = cfg["chunked_training"]
    ct.update(chunk_size=64, shared_prompt_groups=4)
    if arm == "dense":
        ct.update(tree_token_budget=512, bucket_size=64)
    else:
        ct.update(bucket_size=64, epsilon=0.3)
    cfg["data"].update(max_length=512, train_samples=8)
    hf = cfg["hf_trainer"]
    # the arm's own activation checkpointing (the students' inside each decoder layer: chunked_training.layer_checkpoint)
    checkpointing = hf["fsdp_config"]["activation_checkpointing"]
    for key in ("fsdp", "fsdp_config"):
        hf.pop(key)
    hf.update(output_dir=str(tmp_path / f"out-{arm}"), use_cpu=True, bf16=False, per_device_train_batch_size=4,
              gradient_accumulation_steps=2, learning_rate=1e-3, warmup_steps=1,
              fsdp_config={"activation_checkpointing": checkpointing,
                           "transformer_layer_cls_to_wrap": ["Qwen3DecoderLayerAtom"]})
    rl = cfg["rl"]
    # the repo's sampler (the configs' SGLang sampler runs in the SGLang image)
    rl.update(iterations=2, keep_every=1, groups=2, samples_per_prompt=4, prompts_per_round=3, max_rounds=3, min_groups=2,
              max_tokens=24, max_model_len=512, max_input_tokens=480, global_batch=8, pool_subset=6,
              sampler="atom", sample_groups_per_batch=2, sampler_cuda_graph=False,
              base_model=str(start) if arm == "dense" else TOKENIZER)
    rl["pool"] = str(_pool(tmp_path, rl))
    path = tmp_path / f"config-{arm}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _update(tmp_path: Path, arm: str, config: Path, k: int, model: Path, cursor: int) -> dict:
    """One update as the loop runs it: rounds of sample + build until the build takes the
    groups, then config and the training entry point."""
    it = tmp_path / f"iter-{arm}-{k}"
    for rnd in range(3):
        code, out = _stage(tmp_path, ["sample", "--config", str(config), "--model", str(model), "--iter-dir", str(it),
                                      "--cursor", str(cursor), "--round", str(rnd), "--dtype", "float32"])
        assert code == 0 and "atom sampler" in out, out
        code, out = _stage(tmp_path, ["build", "--config", str(config), "--iter-dir", str(it), "--cursor", str(cursor)],
                           prefix=REWARD)
        assert f"ROUND {rnd}: prompts 3" in out, out
        if code == 0:
            break
        assert code == 3, out
    assert code == 0, out
    stats = json.loads((it / "stats.json").read_text())
    assert stats["rows"] == 8 and len(stats["rounds_detail"]) == rnd + 1, stats
    output_dir = tmp_path / f"out-{arm}"
    code, _ = _stage(tmp_path, ["config", "--config", str(config), "--iter-dir", str(it), "--iteration", str(k), "--gpus", "1",
                                "--out", str(it / "train-config.yaml"), "--output-dir", str(output_dir)])
    assert code == 0
    train_config = it / "train-config.yaml"
    _run(tmp_path, "import atom.training.data as d\nfrom pathlib import Path\n"
                   f"d._get_module_dir = lambda: Path({str(it / 'module')!r})\n"
                   "from models.qwen3.train import main\n"
                   f"sys.argv = ['train', '--config', {str(train_config)!r}, '--prepare-dataset-only']; main()\n"
                   f"sys.argv = ['train', '--config', {str(train_config)!r}]; main()\n")
    state = json.loads((output_dir / f"checkpoint-{k + 1}" / "trainer_state.json").read_text())
    logged = [h for h in state["log_history"] if h.get("step") == k + 1 and "gl_pg_logp_mismatch" in h]
    assert len(logged) == 1, state["log_history"]
    return {**logged[0], "cursor_next": stats["cursor_next"]}


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["dense", "mw", "sw"])
def test_two_golongrl_updates(tmp_path, arm):
    pytest.importorskip("pyarrow")
    if DATA.is_dir():  # the release's rows reach every scorer
        pytest.importorskip("math_verify")
        pytest.importorskip("rouge")
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{TOKENIZER} tokenizer unavailable: {e}")
    models = _models(tmp_path)
    start = models[arm]
    config = _config(tmp_path, arm, start)
    model0 = tmp_path / "export-0"
    assert _stage(tmp_path, ["export", "--config", str(config), "--model", str(start), "--out", str(model0)])[0] == 0
    first = _update(tmp_path, arm, config, 0, model0, 0)
    # the sampler's policy is the trainer's (the loop's first-step gate: |ratio - 1| < .05, gap < .1)
    assert first["gl_pg_logp_mismatch"] < 1e-4 and abs(first["gl_pg_ratio_mean"] - 1) < 1e-4, first
    # the second update samples the exported checkpoint and resumes from it
    model1 = tmp_path / "export-1"
    assert _stage(tmp_path, ["export", "--config", str(config), "--checkpoint", str(tmp_path / f"out-{arm}" / "checkpoint-1"),
                             "--out", str(model1)])[0] == 0
    assert not (model1 / "adapter").exists()
    from safetensors.torch import load_file

    def weights(directory):
        out = {}
        for shard in sorted(directory.glob("*.safetensors")):
            out.update(load_file(str(shard)))
        return out

    # the warmup's first update has learning rate zero: the weights are the start's
    before, after = weights(model0 / "base"), weights(model1 / "base")
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    second = _update(tmp_path, arm, config, 1, model1, first["cursor_next"])
    assert second["grad_norm"] > 0, second
    # a loadable student of the second update (full fine-tuning: no adapter)
    it = tmp_path / f"iter-{arm}-1"
    student = tmp_path / "student-2"
    _run(tmp_path, "import runpy\n"
                   f"sys.argv = ['extract', '--config', {str(it / 'train-config.yaml')!r}, '--checkpoint', "
                   f"{str(tmp_path / f'out-{arm}' / 'checkpoint-2')!r}, '--output', {str(student)!r}]\n"
                   "runpy.run_module('models.qwen3.extract', run_name='__main__')\n")
    trained, begun = weights(student), weights(start)
    changed = [k for k in begun if k in trained and not torch.equal(begun[k].float(), trained[k].float())]
    assert "model.embed_tokens.weight" in changed and any("mlp" in k for k in changed), changed
    print(f"{arm}: first step gap {first['gl_pg_logp_mismatch']:.2e} ratio {first['gl_pg_ratio_mean']:.6f}; "
          f"second step grad norm {second['grad_norm']:.4f}, {len(changed)} tensors changed")
