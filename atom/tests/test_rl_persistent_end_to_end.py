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
"""The colocated loop (scripts/rl_persistent.py beside scripts/rl_sglang.py serve) end to end on CPU
for the student arms (RefMem, one-shot), from the real configs with only the sizes shrunk, as
scripts/rl_loop.sh colocated runs it on one GPU, continuing a run the staged loop
(scripts/rl_loop.sh staged) started. Iteration 0 goes through the staged stages (export, the streamed
sampler, the rewarder, build, config, the training entry point) and stops before the staged loop's
next pass extracts the kept student of iteration 1. The colocated job then exports the start,
starts the service (READY), runs the fit (one worst-case step, then the service's probe) and the
loop: iterations 1 and 2, each the trainer's weights handed to the service, sampled, rewarded,
built and trained. The service's engine stands in for sglang.Engine (SGLang runs in its own
image): it samples with the repo's own sampler from the export it last loaded, and a generate or
load on released memory fails. Every iteration passes the sampler-vs-trainer gate on the eviction
policy the trainer handed over (the policy moves at every update), and every kept student is
extracted, the resumed checkpoint's included."""
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import test_golongrl_end_to_end as golong  # noqa: E402

pytestmark = pytest.mark.slow

EOS = (151645, 151643)  # <|im_end|>, <|endoftext|>: the sampler's stop tokens
SERVICE = ("import rl_sglang\nfrom types import SimpleNamespace\nfrom test_rl_persistent_end_to_end import Engine\n"
           "rl_sglang.start = Engine.start\n")


class Engine:
    """sglang.Engine as scripts/rl_sglang.py drives it (start, release and resume, load,
    generate, flush, shutdown), sampling with the repo's sampler (rl_rollout._mw_policy and
    _mw_generate, float32) from the export it last loaded; each load prints the sum of the
    loaded eviction policy's weights."""

    @classmethod
    def start(cls, cfg, rl, base, seed, colocated=False):
        return cls(cfg, rl, Path(base), seed)

    def __init__(self, cfg, rl, base: Path, seed: int):
        self.cfg, self.rl, self.seed, self.calls, self.released = cfg, rl, seed, 0, False
        self.loop = asyncio.new_event_loop()
        self.server_args = SimpleNamespace(json_model_override_args=json.dumps({"dms_fused": rl["sglang_fused"]}))
        self.update_weights_from_disk(str(base))

    def update_weights_from_disk(self, path: str):
        import tempfile

        import rl_rollout as rr

        assert not self.released, "weights loaded into released memory"
        model, config = Path(path).parent, json.loads((Path(path) / "config.json").read_text())
        if config.get("dms_multi_window_gate_only"):
            # SGLang's export of the one-shot arm names the gate-only path; the repo's sampler serves
            # the same weights as the one-shot student (the config models.qwen3.extract writes for it)
            model = Path(tempfile.mkdtemp())
            (model / "base").mkdir()
            for f in Path(path).iterdir():
                if f.name != "config.json":
                    (model / "base" / f.name).symlink_to(f)
            config.update(dms_multi_window_enabled=False, dms_multi_window_gate_only=False,
                          dms_multi_window_key_gate=False, dms_multi_window_scorer=None)
            (model / "base" / "config.json").write_text(json.dumps(config))
        self.model = rr._mw_policy(SimpleNamespace(model=str(model), dtype="float32"), self.cfg, self.rl)
        policy = sum(float(p.double().sum()) for name, p in self.model.named_parameters() if ".dms_" in name)
        print(f"ENGINE loaded {path} policy {policy:.9e}", flush=True)
        return True, "loaded"

    def release_memory_occupation(self):
        assert not self.released
        self.released = True

    def resume_memory_occupation(self):
        assert self.released
        self.released = False

    def flush_cache(self):
        return SimpleNamespace(success=True)

    async def async_generate(self, input_ids, sampling_params, return_logprob=False, stream=False):
        import rl_rollout as rr

        assert not self.released, "a generate on released memory"
        self.calls += 1
        rl = {**self.rl, "samples_per_prompt": sampling_params["n"], "max_tokens": sampling_params["max_new_tokens"]}
        eos = set(sampling_params.get("stop_token_ids") or EOS)
        (samples,), *_ = rr._mw_generate(self.model, [(self.seed * 1_000_003 + self.calls, list(input_ids))], rl, eos,
                                          EOS[1], self.rl["sampler_prefill_chunk"])
        outs = [{"index": j, "output_ids": s["completion_ids"],
                 "meta_info": {"output_token_logprobs": [[p, t, None] for p, t in zip(s["logprobs"], s["completion_ids"])],
                               "finish_reason": {"type": s["finish_reason"]}, "completion_tokens": len(s["completion_ids"])}}
                for j, s in enumerate(samples)]
        if not stream:
            return outs

        async def streamed():
            for out in outs:
                yield out

        return streamed()

    def shutdown(self):
        self.loop.close()


def _env(tmp_path: Path) -> dict:
    return {**os.environ, "HF_DATASETS_CACHE": str(tmp_path / "hf_datasets"), "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}


def _config(tmp_path: Path, arm: str, start: Path) -> Path:
    """test_golongrl_end_to_end's config of the arm, sampled through the SGLang path, three
    updates, each moving the weights and the eviction policy."""
    path = golong._config(tmp_path, arm, start)
    cfg = yaml.safe_load(path.read_text())
    cfg["chunked_training"]["scorer_learning_rate"] = 1e-2
    cfg["hf_trainer"]["warmup_steps"] = 0
    cfg["rl"].update(iterations=3, sampler="sglang", sglang_prompts_in_flight=2, sample_groups_per_batch=1)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _staged_iteration_0(tmp_path: Path, config: Path, start: Path, run_root: Path, out_dir: Path) -> None:
    """The staged loop's first pass under rl.sampler sglang, the rewarder after the sampler."""
    it = run_root / "iter-0000"
    model = tmp_path / "vllm-0000"
    assert golong._stage(tmp_path, ["export", "--config", str(config), "--model", str(start), "--out", str(model)])[0] == 0
    code, out = golong._stage(tmp_path, ["sample", "--config", str(config), "--model", str(model), "--iter-dir", str(it),
                                         "--cursor", "0", "--launch", "staged"], prefix=SERVICE)
    assert code == 0 and "SAMPLE DONE shard 0" in out, out
    (it / "SAMPLED").touch()
    code, out = golong._stage(tmp_path, ["reward", "--config", str(config), "--iter-dir", str(it), "--launch", "staged"],
                              prefix=golong.REWARD)
    assert code == 0, out
    code, out = golong._stage(tmp_path, ["build", "--config", str(config), "--iter-dir", str(it), "--cursor", "0",
                                         "--multiple", "1"], prefix=golong.REWARD)
    assert code == 0 and "BUILD DONE rows=8" in out, out
    train_config = it / "train-config.yaml"
    assert golong._stage(tmp_path, ["config", "--config", str(config), "--iter-dir", str(it), "--iteration", "0", "--gpus", "1",
                                    "--out", str(train_config), "--output-dir", str(out_dir)])[0] == 0
    golong._run(tmp_path, "import atom.training.data as d\nfrom pathlib import Path\n"
                          f"d._get_module_dir = lambda: Path({str(it)!r})\n"
                          "from models.qwen3.train import main\n"
                          f"sys.argv = ['train', '--config', {str(train_config)!r}, '--prepare-dataset-only']; main()\n"
                          f"sys.argv = ['train', '--config', {str(train_config)!r}]; main()\n")
    assert (out_dir / "checkpoint-1").is_dir()


def _colocated(tmp_path: Path, config: Path, start: Path, run_root: Path, out_dir: Path, keep: Path) -> tuple[str, str, str]:
    """The colocated loop's steps: the start export, the service, the fit, the loop, STOP;
    (fit output, loop output, service log)."""
    handoff = tmp_path / "handoff"
    assert golong._stage(tmp_path, ["export", "--config", str(config), "--model", str(start), "--out",
                                    str(handoff / "start")])[0] == 0
    log = tmp_path / "serve.log"
    args = f"SimpleNamespace(config={str(config)!r}, run_root={str(run_root)!r}, model={str(handoff / 'start')!r}, shard=0)"
    with open(log, "w") as f:
        service = subprocess.Popen([sys.executable, "-c", golong.PREAMBLE + SERVICE + f"sys.exit(rl_sglang.serve_main({args}))\n"],
                                   cwd=ROOT, env=_env(tmp_path), stdout=f, stderr=subprocess.STDOUT)
    try:
        end = time.time() + 600
        while not (run_root / "READY-s0").exists():
            assert service.poll() is None and time.time() < end, log.read_text()[-4000:]
            time.sleep(1)
        common = ["--config", str(config), "--run-root", str(run_root), "--output-dir", str(out_dir), "--handoff",
                  str(handoff), "--keep-dir", str(keep)]
        fit = golong._run(tmp_path, golong.REWARD + "import rl_persistent\n"
                                    f"sys.exit(rl_persistent.main({[*common, '--fit', '--probe-model', str(handoff / 'start'), '--fit-rows', str(run_root / 'iter-0000' / 'rows.jsonl')]!r}))\n")
        loop = golong._run(tmp_path, golong.REWARD + f"import rl_persistent\nsys.exit(rl_persistent.main({common!r}))\n")
    finally:
        (run_root / "STOP").touch()
        try:
            service.wait(timeout=120)
        except subprocess.TimeoutExpired:
            service.kill()
    assert service.returncode == 0, log.read_text()[-4000:]
    return fit, loop, log.read_text()


@pytest.mark.parametrize("arm", ["mw", "sw"])
def test_the_colocated_loop_continues_a_staged_run_of_a_student(tmp_path, arm):
    pytest.importorskip("pyarrow")
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    start = golong._models(tmp_path)[arm]
    config = _config(tmp_path, arm, start)
    run_root, out_dir, keep = tmp_path / "run", tmp_path / "big" / "outputs", tmp_path / "big" / "keep"
    _staged_iteration_0(tmp_path, config, start, run_root, out_dir)
    fit, loop, serve = _colocated(tmp_path, config, start, run_root, out_dir, keep)
    # the fit: a worst-case step on the staged iteration's real text, then the service's probe on the start
    assert "FIT rank 0: one step of 8 worst-case rows (prompts up to 480 + 24 tokens) per rank" in fit, fit[-3000:]
    assert re.search(r"FIT rows: 2 groups of 4, prompts \[\d+, \d+\] tokens \+ 24 per answer, real text from .*iter-0000/rows\.jsonl", fit), fit[-3000:]
    assert re.search(r"SERVE shard 0: probe of a group on a \d+-token prompt, fused decode", serve), serve[-3000:]
    # the loop resumes the staged run's checkpoint: iterations 1 and 2, each through the gate; the gap
    # is the export's bf16 rounding alone (a service sampling the previous iteration's weights lands far
    # above the bound here and still within the gate's)
    gaps = []
    for k in (1, 2):
        m = re.search(rf"FIRST STEP of iteration {k} \(step {k + 1}\) sampler vs trainer: ratio ([0-9.]+) gap ([0-9.e-]+) (PASS|FAIL)", loop)
        assert m and m.group(3) == "PASS" and float(m.group(2)) < 1e-2, loop[-4000:]
        assert f"SERVE iter-{k:04d} shard 0" in serve
        gaps.append(float(m.group(2)))
    assert "RL LOOP DONE: 3 iterations, checkpoint-3" in loop, loop[-3000:]
    # the service sampled each iteration with the policy the trainer handed over, and it moved
    loads = re.findall(r"ENGINE loaded (\S+) policy (\S+)", serve)
    assert [Path(p).parent.name for p, _ in loads] == ["start", "start", "policy-0001", "policy-0002"], loads
    policies = [float(v) for _, v in loads]
    assert policies[0] == policies[1] != policies[2] != policies[3], policies
    # every kept student extracted, the resumed checkpoint's (iteration 1) included; one checkpoint left
    assert "KEEP iteration 1: extracting" in loop and "KEPT iteration 1" in loop, loop[-3000:]
    assert sorted(p.name for p in keep.iterdir()) == ["student-iter0001", "student-iter0002", "student-iter0003"]
    assert sorted(p.name for p in out_dir.glob("checkpoint-*")) == ["checkpoint-3"]
    assert not list((tmp_path / "handoff").glob("policy-*"))  # each iteration's hand-off removed once built
    print(f"{arm}: colocated first-step gaps {gaps}, eviction policy sums loaded {policies}")
