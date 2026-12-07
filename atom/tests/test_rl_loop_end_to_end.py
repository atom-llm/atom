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
"""scripts/rl_loop.sh end to end on CPU: the driver itself runs the loop's real entry points on the
tiny RefMem student of tests/test_golongrl_end_to_end.py, from the real config with only the sizes
shrunk (tests/test_rl_persistent_end_to_end.py's). `python`, `python3` and `accelerate` on PATH are
shims that run the entry point the driver names, with its arguments, in one CPU process: the
kernels' CPU stand-ins first, the reward given a part that makes groups differ (random answers
score 0 under the rule rewards), and sglang.Engine replaced by that test's engine, which samples
with the repo's own sampler from the export it last loaded. nvidia-smi is a stub.

staged: one update, then a second start with one more iteration asked for, which resumes from the
first's checkpoint and cursor (export, the streamed sampler beside the rewarder, build, config, the
dataset, the training entry point, the first-step check, the kept students); a third start finds
the run finished. colocated: the same run continued for a third update (the start export, the
service, the fit on the staged rows, the loop)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]

import test_golongrl_end_to_end as golong  # noqa: E402
import test_rl_persistent_end_to_end as colocated  # noqa: E402

pytestmark = pytest.mark.slow

SHIM = f"#!{sys.executable}\n" + r'''import importlib, os, sys, textwrap
from pathlib import Path

tree, name, argv = Path(os.environ["ATOM_TREE"]), Path(sys.argv[0]).name, sys.argv[1:]
if name == "accelerate":  # accelerate launch --num_processes 1 --num_machines 1 <-m module | script> ...: the one process
    assert argv[:5] == ["launch", "--num_processes", "1", "--num_machines", "1"], argv
    argv = argv[5:]
if argv[:1] == ["-"]:  # a check of the loop's own (the base model's files in the Hub cache aside)
    code = sys.stdin.read().replace("try_to_load_from_cache(base, name)", '"cached"')
    sys.argv = ["-", *argv[1:]]
    exec(compile(code, "<stdin>", "exec"), {"__name__": "__main__"})
    sys.exit(0)
if argv[:1] == ["-c"]:
    if "importlib.import_module" in argv[1]:  # the rule rewards' packages: the test's rows need none
        sys.exit(0)
    sys.argv = ["-c", *argv[2:]]
    exec(argv[1], {"__name__": "__main__"})
    sys.exit(0)
sys.path[:0] = [str(tree), str(tree / "tests"), str(tree / "scripts")]
import test_golongrl_end_to_end as golong

# with the compiled core off (the loop's extract) the projections are already the plain functions
exec(golong.PREAMBLE.replace("._torchdynamo_orig_callable", "") if os.environ.get("ATOM_DISABLE_CORE_COMPILE") == "1" else golong.PREAMBLE)
module, rest = (argv[1], argv[2:]) if argv[0] == "-m" else (Path(argv[0]).stem, argv[1:])
if module in ("rl_rollout", "rl_persistent"):
    exec(golong.REWARD)
if module in ("rl_rollout", "rl_sglang"):
    import test_rl_persistent_end_to_end as colocated

    exec(colocated.SERVICE)
entry = importlib.import_module(module)
source, mark = Path(entry.__file__).read_text(), '\nif __name__ == "__main__":\n'
sys.argv = [entry.__file__, *rest]
exec(compile(textwrap.dedent(source[source.index(mark) + len(mark):]), entry.__file__, "exec"), entry.__dict__)
'''
NVIDIA_SMI = f"#!{sys.executable}\n" + r'''import sys
print("143771" if any("memory.total" in a for a in sys.argv) else "2048")
'''


def _loop(tmp_path: Path, mode: str, config: Path, **env) -> str:
    run = subprocess.run(
        ["bash", str(tmp_path / "atom" / "scripts" / "rl_loop.sh"), mode], capture_output=True, text=True, timeout=7200,
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "ATOM_TREE": str(tmp_path / "atom"),
             "CONFIG": str(config), "GPUS": "1", "CUDA_VISIBLE_DEVICES": "0", "RL_ROOT": str(tmp_path / "rl"),
             "RL_BIG": str(tmp_path / "big"), "JOB": "t", "WANDB": "0", "WANDB_MODE": "disabled",
             "HANDOFF_ROOT": str(tmp_path / "shm"), "TOKENIZERS_PARALLELISM": "false", **env})
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-6000:]
    return run.stdout


def _with_iterations(config: Path, iterations: int) -> Path:
    cfg = yaml.safe_load(config.read_text())
    cfg["rl"]["iterations"] = iterations
    path = config.with_name(f"{config.stem}-{iterations}.yaml")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def test_the_driver_runs_the_staged_loop_resumes_it_and_continues_it_colocated(tmp_path):
    pytest.importorskip("pyarrow")
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(golong.TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{golong.TOKENIZER} tokenizer unavailable: {e}")
    # a checkout of its own: the loop links each iteration's dataset cache into atom/training
    shutil.copytree(ROOT, tmp_path / "atom", ignore=shutil.ignore_patterns(
        "__pycache__", "datasets_cache", "outputs", "wandb", ".pytest_cache", "*.egg-info"))
    (tmp_path / "bin").mkdir()
    (tmp_path / "shm").mkdir()
    for name, text in (("python", SHIM), ("python3", SHIM), ("accelerate", SHIM), ("nvidia-smi", NVIDIA_SMI)):
        (tmp_path / "bin" / name).write_text(text)
        (tmp_path / "bin" / name).chmod(0o755)
    start = golong._models(tmp_path)["mw"]
    config = colocated._config(tmp_path, "mw", start)  # three updates, sampled through the SGLang path
    root, big = tmp_path / "rl" / "rl-mw-4b-160k", tmp_path / "big" / "rl-mw-4b-160k"

    # staged, one update
    out = _loop(tmp_path, "staged", _with_iterations(config, 1))
    assert "=== ITERATION 0 (checkpoint-0, cursor 0)" in out, out[-3000:]
    first = re.search(r"FIRST STEP of iteration 0 \(step 1\) sampler vs trainer: ratio ([0-9.]+) gap ([0-9.e-]+) PASS", out)
    assert first and float(first.group(2)) < 1e-2, out[-3000:]
    assert "KEPT iteration 1" in out and "RL LOOP DONE: 1 iterations, checkpoint-1" in out, out[-3000:]
    it0 = root / "iter-0000"
    assert (it0 / "SAMPLED").exists() and (it0 / "rows.jsonl").stat().st_size and (it0 / "train-config.yaml").exists()
    assert "SAMPLE DONE shard 0" in next(it0.glob("sample-s0-t-*.log")).read_text()
    assert next(it0.glob("reward-t-*.log")).exists() and next(it0.glob("rewards-t-*.jsonl")).stat().st_size
    assert (big / "keep" / "student-iter0001" / "config.json").exists() and not list(big.glob("sampler-*"))
    link = tmp_path / "atom" / "atom" / "training" / "datasets_cache"
    assert link.is_symlink() and os.readlink(link) == str(it0 / "datasets_cache") and any((it0 / "datasets_cache").iterdir())
    assert not (ROOT / "atom" / "training" / "datasets_cache").is_symlink()  # the tree the test runs from is untouched
    cursor = json.loads((it0 / "stats.json").read_text())["cursor_next"]

    # a second start asked for one more: it resumes from the checkpoint and the cursor
    out = _loop(tmp_path, "staged", _with_iterations(config, 2))
    assert "=== ITERATION 0" not in out and f"=== ITERATION 1 (checkpoint-1, cursor {cursor})" in out, out[-3000:]
    assert re.search(r"FIRST STEP of iteration 1 \(step 2\) sampler vs trainer: ratio [0-9.]+ gap [0-9.e-]+ PASS", out), out[-3000:]
    assert "KEPT iteration 2" in out and "RL LOOP DONE: 2 iterations, checkpoint-2" in out, out[-3000:]
    assert sorted(p.name for p in (big / "outputs").glob("checkpoint-*")) == ["checkpoint-1", "checkpoint-2"]
    assert not (it0 / "rows.jsonl").exists() and (root / "iter-0001" / "rows.jsonl").exists()  # two behind: cleaned
    # a third start finds the run finished
    out = _loop(tmp_path, "staged", _with_iterations(config, 2))
    assert "=== ITERATION" not in out and "RL LOOP DONE: 2 iterations, checkpoint-2" in out, out[-3000:]

    # colocated: the fit on the staged rows, then the third update of the same run
    out = _loop(tmp_path, "colocated", config, STAGE="loop", FIT_ROWS=str(root / "iter-0001" / "rows.jsonl"))
    assert "SERVICES RELEASED used GiB 2.0 of 140.4" in out and "FIT rank 0: one step of 8 worst-case rows" in out, out[-4000:]
    assert "FIT train peak used GiB 2.0 of 140.4 : PASS" in out and "FIT probe peak used GiB 2.0 of 140.4 : PASS" in out, out[-4000:]
    assert "FIT PASS (margin 4 GiB, the fit's exit 0)" in out and (root / "FIT_PASS").exists(), out[-4000:]
    gate = re.search(r"FIRST STEP of iteration 2 \(step 3\) sampler vs trainer: ratio [0-9.]+ gap ([0-9.e-]+) PASS", out)
    assert gate and float(gate.group(1)) < 1e-2, out[-4000:]
    assert "RL LOOP DONE: 3 iterations, checkpoint-3" in out and "MEMORY sample peak used GiB 2.0 of 140.4" in out, out[-4000:]
    serve = (root / "serve-s0-t.log").read_text()
    assert "SERVE iter-0002 shard 0" in serve and re.search(r"SERVE shard 0: probe of a group on a \d+-token prompt", serve), serve[-3000:]
    # the service sampled the third update with the policy the trainer handed over
    loads = [Path(p).parent.name for p in re.findall(r"ENGINE loaded (\S+) policy", serve)]
    assert loads[0] == "start" and loads[-1] == "policy-0002", loads
    assert sorted(p.name for p in (big / "keep").iterdir()) == ["student-iter0001", "student-iter0002", "student-iter0003"]
    assert (root / "STOP").exists() and not list((tmp_path / "shm").iterdir())  # the services stopped, the hand-off removed
