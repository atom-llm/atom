#!/usr/bin/env python3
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
"""The policy-gradient loop with the trainer kept alive (rl.sampler sglang), on the
GPUs of one SGLang sampler service each (scripts/rl_sglang.py serve, the SGLang
image), the two alternating.

Every iteration is one HF Trainer epoch of one optimizer step; iterating its train
dataloader runs the iteration's sampling first:
  1. every rank joins the gather of the trainer's full state dict (the one its
     checkpoint saves); rank 0 writes it as rl_rollout export writes a checkpoint's
     (bf16, the export's key set and config) under --handoff, every rank frees its
     cached GPU memory, and rank 0 publishes <iter>/WEIGHTS;
  2. the services resume their memory, load the weights (the cache flushed), stream
     the iteration's prompts and release their memory again; rank 0 rewards the
     prompts as they land (rl_rollout reward) and, once every service is done, builds
     the rows (rl_rollout build) and writes <iter>/BUILT, which the other ranks wait
     for with no collective pending;
  3. the iteration's dataset, rollout targets and dataloader are built as the staged
     loop's trainer builds them (models.qwen3.train on the config stage's data block,
     the trainer's own get_train_dataloader), under the random state the staged
     loop's resume restores.
The update is therefore the staged loop's (scripts/rl_loop.sh staged): the
same selection, rows, targets, batches and accumulation, and the same model,
optimizer and scheduler state, kept in memory instead of reloaded. An iteration
already built keeps its rows; one being sampled keeps its finished prompts. A
checkpoint is saved every iteration and only the latest kept; a kept student is
extracted from its iteration's checkpoint (models.qwen3.extract) while the next
iteration samples, the checkpoint a start resumes from included. Every step prints
the staged loop's TRAINED and FIRST STEP lines; a failed first step stops the run
(FIRST_STEP_FAILED) and, as the staged loop, refuses every later start.

--fit: one optimizer step on worst-case rows (two groups per rank, each a prompt and its
answers of rl.max_tokens), nothing saved,
and every rank's peak of reserved GPU memory: the training phase beside the released
services. With --probe-model, then the sampling phase beside the trainer's resident
state: each service's probe (rl_sglang.probe: a group decoding on the longest early
pool prompt). Its phases are marked in <run root>/fit/phases.log. With
ATOM_TORCH_PROFILE_STEP=1 the step runs under torch.profiler (atom.extend_profile): rank 0
prints its PROFILE lines, every rank writes <run root>/fit/profile.torchprof.step1.rank<r>.txt.
The rows' content: with --fit-rows (sampled rows, required for an arm with an eviction policy,
whose memory depends on what it reads) real text: the file's groups with the longest prompts
(at most rl.max_input_tokens), each answer its own completion continued by the file's other
completions to rl.max_tokens; without, for dense (its memory does not depend on the content),
a prompt of rl.max_input_tokens random tokens and random answers.
"""

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from transformers import Trainer, TrainerCallback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rl_rollout as rr  # noqa: E402

POLL = 5.0  # seconds between reads of the hand-shake files


def training_config(cfg: dict, rl: dict, gpus: int, output_dir: str, wandb: bool) -> tuple[dict, int]:
    """The config stage's training config (rl_rollout config_main) for the whole run: its
    batch and accumulation, a checkpoint per iteration with only the latest kept, the
    run's max_steps; (config, optimizer steps per iteration)."""
    rows = rl["groups"] * rl["samples_per_prompt"]
    group = int(cfg["chunked_training"].get("shared_prompt_groups", 0) or 0)
    per_device = group if group else 1
    assert group in (0, rl["samples_per_prompt"]) and cfg["hf_trainer"]["per_device_train_batch_size"] == per_device
    global_batch = rl["global_batch"]
    assert rows % global_batch == 0 and global_batch % (gpus * per_device) == 0, (rows, global_batch, gpus, per_device)
    steps = rows // global_batch
    out = json.loads(json.dumps(cfg))
    out["data"].update(blend="RolloutRows:1.0", train_samples=rows)
    out["hf_trainer"].update(max_steps=steps * rl["iterations"], save_steps=steps, save_total_limit=1,
                             gradient_accumulation_steps=global_batch // (gpus * per_device),
                             resume_from_checkpoint="auto", ignore_data_skip=True, output_dir=str(output_dir))
    if wandb:
        out["hf_trainer"]["report_to"] = ["wandb"]
    return out, steps


def build(cfg: dict):
    """models.qwen3.train's chunked-extend trainer for ``cfg`` with no dataset yet:
    (trainer, collator, configured tokenizer, the checkpoint it resumes from)."""
    from atom.chunked_training import ChunkedTrainingConfig
    from atom.extend_profile import profile_callbacks
    from atom.training.checkpoints import resolve_checkpoint
    from atom.training.data import ConfiguredTokenizer, configure_assistant_masking
    from atom.training.engine import (DistillationModelArguments, DistillMaskCollator, AtomTrainerState, ModelArguments,
                                     ModifiedTrainer, get_tokenizer)
    from models.qwen3 import train as T
    from transformers import TrainingArguments

    model_cfg, dms_cfg, data_cfg, hf = cfg["model"], cfg["dms"], cfg["data"], cfg["hf_trainer"]
    ct = ChunkedTrainingConfig(**{k: v for k, v in cfg["chunked_training"].items() if k != "enabled"})
    assert ct.loss_on_assistant_only == bool(data_cfg.get("assistant_only_distill", False))
    assert ct.trim_padding == bool(data_cfg.get("one_per_window", False))
    model_args = DistillationModelArguments(
        student=ModelArguments(
            model_name_or_path=model_cfg["name"], dtype=model_cfg.get("dtype", "float32"),
            forward_fn_kwargs=model_cfg.get("forward_fn_kwargs", {}), rope_scaling=model_cfg.get("rope_scaling"),
            tokenizer_name_or_path=model_cfg.get("tokenizer_name")))
    resume = resolve_checkpoint(cfg)
    if resume:
        hf["resume_from_checkpoint"] = resume
    args = TrainingArguments(**hf)
    tokenizer = get_tokenizer(model_args.student)
    configured = ConfiguredTokenizer(tokenizer=tokenizer, apply_chat_template_kwargs=data_cfg.get("tokenizer_kwargs", {}),
                                     encode_kwargs={})
    configure_assistant_masking(data_cfg, configured, hf, ct)
    T.save_config(cfg, args.output_dir)
    state = AtomTrainerState()
    model = T.build_chunked_extend_model(model_args=model_args, training_args=args, dms_cfg=dms_cfg, tokenizer=tokenizer,
                                         trainer_state=state, chunked_training_config=ct)
    tokenizer.padding_side = "right"  # one_per_window: pads after the sample
    collator = DistillMaskCollator(tokenizer=tokenizer, padding="max_length", max_length=data_cfg["max_length"],
                                   return_tensors="pt", rollout_targets=None)
    trainer = ModifiedTrainer(trainer_state=state, chunked_training_config=ct,
                              source_names=[entry.split(":")[0] for entry in data_cfg["blend"].split(",")], model=model,
                              args=args, train_dataset=None, eval_dataset=None, data_collator=collator,
                              callbacks=profile_callbacks(cfg) or None)
    state.set_trainer(trainer)
    return trainer, collator, configured, resume


def iteration_dataset(cfg: dict, it: Path, configured, rank0: bool):
    """The iteration's training rows as the staged loop's trainer reads them (its data
    caches in the iteration dir; rank 0 builds them, the other ranks then load them)."""
    import datasets

    import atom.training.data as data
    from models.qwen3 import train as T

    data_cfg = {**cfg["data"], "rollout_rows": str(it / "rows.jsonl"), "rollout_targets": str(it / "targets")}
    datasets.config.HF_DATASETS_CACHE = Path(it / "hf_datasets_cache")
    data._get_module_dir = lambda: it  # its datasets_cache, where the staged loop links it
    data.set_rollout_rows(data_cfg["rollout_rows"])
    job = os.environ.get("SLURM_JOB_ID", "local")  # this job's build, not an earlier start's
    if not rank0:
        wait_for(it / "DATA", it / "FAILED", job)
    dataset = T._create_train_dataset(data_cfg, configured, keep_order=True)
    if rank0:
        (it / "DATA").write_text(job)
    return dataset, data_cfg["rollout_targets"]


def wait_for(path: Path, failed: Path, content: str | None = None) -> None:
    while not path.exists() or (content is not None and path.read_text() != content):
        if failed.exists():
            raise RuntimeError(f"{failed}: {failed.read_text().strip()}")
        time.sleep(POLL)


def _rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _set_rng(state) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


class Run:
    """The loop's iterations on the trainer (module docstring)."""

    def __init__(self, args, cfg: dict, rl: dict, trainer, collator, configured, steps: int):
        self.args, self.cfg, self.rl, self.steps = args, cfg, rl, steps
        self.trainer, self.collator, self.configured = trainer, collator, configured
        self.root, self.handoff = Path(args.run_root), Path(args.handoff)
        self.rank0 = trainer.accelerator.is_main_process
        self.services = args.services or trainer.accelerator.num_processes
        self.extract = None

    def mark(self, phase: str, k: int) -> None:
        """A phase boundary in <run root>/phases.log (rank 0): the job splits its GPU memory log by them."""
        if self.rank0:
            with open(self.root / "phases.log", "a") as f:
                f.write(f"{time.time():.3f} {phase} {k}\n")

    def loader(self, k: int):
        it = self.root / f"iter-{k:04d}"
        it.mkdir(parents=True, exist_ok=True)
        self.mark("sample", k)
        if self.rank0:
            for d in self.root.glob("iter-*"):  # the staged loop's cleanup of iterations two or more behind
                if d.name.split("-")[1].isdigit() and int(d.name.split("-")[1]) <= k - 2:
                    (d / "rows.jsonl").unlink(missing_ok=True)
                    for name in ("targets", "datasets_cache", "hf_datasets_cache"):
                        shutil.rmtree(d / name, ignore_errors=True)
                    for f in d.glob("samples-r*-s*.jsonl"):
                        f.unlink()
        if not (it / "BUILT").exists():
            self.sample(k, it)
        dataset, targets_dir = iteration_dataset(self.cfg, it, self.configured, self.rank0)
        from atom.rollout_targets import RolloutTargets

        targets = RolloutTargets(targets_dir)
        missing = sum(not targets.has(row["input_ids"]) for row in dataset)
        assert not missing, f"{missing} of {len(dataset)} rows of {it} have no rollout targets"
        self.collator.rollout_targets = targets
        self.trainer.train_dataset = dataset
        loader = Trainer.get_train_dataloader(self.trainer)
        loader.set_epoch(k)
        self.mark("train", k)
        return loader

    def sample(self, k: int, it: Path) -> None:
        acc = self.trainer.accelerator
        state = acc.get_state_dict(self.trainer.model)  # the full state dict its checkpoint saves
        policy = self.handoff / f"policy-{k:04d}"
        if self.rank0:
            base, adapter = rr.state_tensors({name: t.detach().cpu() for name, t in state.items()},
                                             keep_dms=self.rl["arm"] == "mw")
            shutil.rmtree(policy, ignore_errors=True)
            rr.write_export(policy, self.cfg, self.rl, base, adapter, f"the trainer at step {self.trainer.state.global_step}")
        del state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the services' room
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if not self.rank0:
            wait_for(it / "BUILT", it / "FAILED")
            return
        try:
            self.publish_and_build(k, it, policy)
        except BaseException as e:
            (it / "FAILED").write_text(f"{type(e).__name__}: {e}\n")
            raise

    def publish_and_build(self, k: int, it: Path, policy: Path) -> None:
        for stale in list(it.glob("SAMPLED*")) + list(it.glob("FAILED*")):
            stale.unlink()
        shutil.rmtree(it / "claims", ignore_errors=True)
        cursor = 0 if k == 0 else json.loads((self.root / f"iter-{k - 1:04d}" / "stats.json").read_text())["cursor_next"]
        launch = f"{os.environ.get('SLURM_JOB_ID', 'local')}-{int(time.time())}"
        began = time.time()
        (it / "WEIGHTS").write_text(json.dumps({"model": str(policy), "cursor": cursor, "launch": launch}))
        print(f"=== ITERATION {k} (step {self.trainer.state.global_step}, cursor {cursor}): weights at {policy}", flush=True)

        def watch():  # SAMPLED once every service is done (or one failed): the rewarder then ends
            while not any(it.glob("FAILED-s*")) and not all((it / f"SAMPLED-s{s}").exists() for s in range(self.services)):
                time.sleep(POLL)
            (it / rr.SAMPLED).touch()

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        rr.reward_main(SimpleNamespace(iter_dir=str(it), launch=launch), self.rl)
        watcher.join()
        failed = sorted(it.glob("FAILED-s*"))
        assert not failed, f"sampler services failed: {[(f.name, f.read_text().strip()) for f in failed]}"
        code = rr.build_main(SimpleNamespace(iter_dir=str(it), cursor=cursor, wandb_step=None,
                                             multiple=self.trainer.accelerator.num_processes), self.rl)
        if code:
            raise RuntimeError(f"FATAL iteration {k}: too few informative groups after {self.rl['max_rounds']} rounds")
        shutil.rmtree(policy, ignore_errors=True)
        stats = json.loads((it / "stats.json").read_text())
        (it / "BUILT").write_text(json.dumps({"seconds": time.time() - began}))
        print(f"SAMPLED iteration {k} in {time.time() - began:.0f} s", flush=True)
        try:
            import wandb

            if wandb.run is not None:  # the trainer's run (the staged build logs these at its step)
                n = self.rl["samples_per_prompt"]
                wandb.run.log({"rl/reward_mean": stats["reward_mean"], "rl/capped_frac": stats["capped_frac"],
                               "rl/informative_frac": stats["informative"] / stats["sampled_prompts"],
                               "rl/completion_tokens": stats["completion_tokens_mean"],
                               **{f"rl/reward_{s}": v["reward_sum"] / (n * v["prompts"]) for s, v in stats["by_source"].items()},
                               "train/global_step": self.trainer.state.global_step})
        except ImportError:
            pass

    def keep(self, step: int) -> None:
        """A loadable student of the iteration ending at ``step``, extracted from its checkpoint."""
        k = step // self.steps
        kept = Path(self.args.keep_dir) / f"student-iter{k:04d}"
        if not self.rank0 or k not in self.rl["keep_iterations"] or kept.exists():
            return
        self.join()
        env = {**os.environ, "ATOM_DISABLE_CORE_COMPILE": "1", "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
        log = open(Path(self.args.keep_dir).parent / f"extract-iter{k:04d}.log", "w")
        checkpoint = Path(self.trainer.args.output_dir) / f"checkpoint-{step}"
        self.extract = (subprocess.Popen([sys.executable, "-m", "models.qwen3.extract", "--config", self.args.config,
                                          "--checkpoint", str(checkpoint), "--output", str(kept)],
                                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), k, log)
        print(f"KEEP iteration {k}: extracting {checkpoint} -> {kept}", flush=True)

    def join(self) -> None:
        if self.extract is not None:
            process, k, log = self.extract
            code = process.wait()
            log.close()
            self.extract = None
            assert code == 0, f"the kept student of iteration {k} failed to extract: {log.name}"
            print(f"KEPT iteration {k}", flush=True)


class Iterations:
    """The trainer's train dataloader: epoch k is iteration k, one optimizer step of
    ``accumulation`` micro-batches per rank; iterating it samples and builds the
    iteration (Run.loader) under the random state at entry, which the staged loop's
    resume restores."""

    def __init__(self, run: Run, accumulation: int):
        self.run, self.accumulation, self.epoch = run, accumulation, 0

    def __len__(self) -> int:
        return self.accumulation

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        state = _rng()
        loader = self.run.loader(self.epoch)
        _set_rng(state)
        return iter(loader)


class Gate(TrainerCallback):
    """The staged loop's per-iteration lines and first-step gate; the kept students."""

    def __init__(self, run: Run):
        self.run = run

    def on_train_begin(self, args, state, control, **kwargs):
        # the checkpoint the run resumes from: a kept iteration whose student no start extracted
        # (the staged loop extracts at the top of the next pass) is extracted while the next iteration samples
        self.run.keep(state.global_step)

    def on_step_begin(self, args, state, control, **kwargs):
        # the exact carry gradient's contract (the reverse pass reproduces the sweep) is checked on a
        # process's first step; the staged loop starts a process per iteration, so here every step's
        # first micro-batch is checked as well
        self.run.trainer._exact_contract_checked = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "gl_pg_ratio_mean" not in logs or "train_runtime" in logs:  # not the closing summary
            return
        k = state.global_step // self.run.steps - 1
        bad = sorted(name for name, v in logs.items() if isinstance(v, float) and not math.isfinite(v))
        ratio, gap = logs["gl_pg_ratio_mean"], logs["gl_pg_logp_mismatch"]
        ok = abs(ratio - 1) < 0.05 and gap < 0.1 and not bad
        line = f"FIRST STEP of iteration {k} (step {state.global_step}) sampler vs trainer: ratio {ratio:.4f} gap {gap:.4f}"
        if state.is_world_process_zero:
            print(f"ITERATION {k} TRAINED steps {state.global_step}-{state.global_step} pg_ratio {ratio:.4f} "
                  f"clip {logs['gl_pg_clip_frac']:.4f} logp_gap {gap:.4f} entropy {logs['gl_token_entropy']:.4f}"
                  + (f" non-finite {bad}" if bad else ""), flush=True)
            print(line, "PASS" if ok else "FAIL", flush=True)
            if not ok:
                (self.run.root / f"iter-{k:04d}" / "FIRST_STEP_FAILED").write_text(line + "\n")
        if not ok:
            control.should_training_stop = True

    def on_step_end(self, args, state, control, **kwargs):
        self.run.mark("end", state.global_step // self.run.steps - 1)
        self.run.join()  # before this step's save rotates the previous checkpoint away

    def on_save(self, args, state, control, **kwargs):
        self.run.keep(state.global_step)


def real_fit_groups(path: Path, groups: int, n: int, max_prompt: int, max_answer: int) -> list:
    """The fit's rows from sampled rows (--fit in the module docstring): [(prompt ids, n answers of
    max_answer ids)] for the `groups` groups with the longest prompts of at most max_prompt tokens."""
    prompts, answers, completions = {}, {}, []
    for row in rr._read_jsonl(path):
        group, start = row["id"].rsplit("#", 1)[0], row["completion_start"]
        prompts[group] = row["token_ids"][:start]
        answers.setdefault(group, []).append(row["token_ids"][start:])
        completions.append(row["token_ids"][start:])
    chosen = sorted((g for g in prompts if len(prompts[g]) <= max_prompt), key=lambda g: -len(prompts[g]))[:groups]
    assert len(chosen) == groups, f"{path}: groups with a prompt of at most {max_prompt} tokens: {len(chosen)} of the {groups} needed"
    out = []
    for g in chosen:
        filled = []
        for j in range(n):
            answer, k = list(answers[g][j % len(answers[g])]), j
            while len(answer) < max_answer:  # the file's other completions, from a different one per answer
                answer += completions[k % len(completions)]
                k += 1
            filled.append(answer[:max_answer])
        out.append((list(prompts[g]), filled))
    return out


def fit_main(args, cfg: dict, rl: dict) -> int:
    """--fit (module docstring)."""
    from atom import rollout_targets as rt
    from transformers import AutoTokenizer

    gpus = int(os.environ.get("WORLD_SIZE", "1"))
    n = rl["samples_per_prompt"]
    fit = json.loads(json.dumps(cfg))
    fit["rl"].update(groups=2 * gpus, global_batch=2 * gpus * n, min_groups=2 * gpus)
    rl_fit = rr.rl_settings(fit)
    it = Path(args.run_root) / "fit"
    tcfg, _ = training_config(fit, rl_fit, gpus, str(it / "out"), wandb=False)
    tcfg["hf_trainer"].update(max_steps=1, save_strategy="no", report_to=[], resume_from_checkpoint=None)
    if int(os.environ.get("ATOM_TORCH_PROFILE_STEP", "0") or 0):  # the step under torch.profiler (atom.extend_profile)
        tcfg.setdefault("experiment", {})["profile_json"] = str(it / "profile.json")
    rank0 = int(os.environ.get("RANK", "0")) == 0
    assert rl["arm"] == "dense" or args.fit_rows, (
        "the fit of an arm with an eviction policy reads real text (--fit-rows): its memory depends on the content")
    if rank0 and not (it / "BUILT").exists():
        rng = np.random.default_rng(0)
        prompt, answer = rl["max_input_tokens"], rl["max_tokens"]
        assert prompt + answer <= cfg["data"]["max_length"], (prompt, answer, cfg["data"]["max_length"])
        if args.fit_rows:
            groups = real_fit_groups(Path(args.fit_rows), rl_fit["groups"], n, prompt, answer)
        else:
            vocab = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer_name") or cfg["model"]["name"]).vocab_size
            groups = [(rng.integers(1000, vocab - 1000, prompt).tolist(),
                       [rng.integers(1000, vocab - 1000, answer).tolist() for _ in range(n)])
                      for _ in range(rl_fit["groups"])]
        shutil.rmtree(it / "targets", ignore_errors=True)
        rows = []
        for g, (ids, answers) in enumerate(groups):
            for j, completion in enumerate(answers):
                full = ids + completion
                rt.write_row(it / "targets", rt.row_key(full), np.arange(len(ids), len(full)),
                             -rng.random(answer), 1.0 if j % 2 else -1.0)
                rows.append({"id": f"fit{g}#{j}", "source": "fit", "token_ids": full, "completion_start": len(ids),
                             "reward": float(j % 2), "advantage": 1.0 if j % 2 else -1.0})
        print(f"FIT rows: {len(groups)} groups of {n}, prompts {sorted(len(p) for p, _ in groups)} tokens + {answer} "
              f"per answer, {'real text from ' + args.fit_rows if args.fit_rows else 'random tokens'}", flush=True)
        it.mkdir(parents=True, exist_ok=True)
        rr._write_jsonl_atomic(rows, it / "rows.jsonl")
        (it / "BUILT").write_text("")
    wait_for(it / "BUILT", it / "FAILED")
    trainer, collator, configured, _ = build(tcfg)
    dataset, targets_dir = iteration_dataset(tcfg, it, configured, rank0)
    from atom.rollout_targets import RolloutTargets

    targets = RolloutTargets(targets_dir)
    missing = sum(not targets.has(row["input_ids"]) for row in dataset)
    assert not missing and len(dataset) == len(rr._read_jsonl(it / "rows.jsonl")), (missing, len(dataset))
    collator.rollout_targets = targets
    trainer.train_dataset = dataset
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    root, services = Path(args.run_root), args.services or int(os.environ.get("WORLD_SIZE", "1"))
    marks = it / "phases.log"
    if rank0:
        marks.write_text(f"{time.time():.3f} train\n")
    began = time.time()
    trainer.train()
    seconds = time.time() - began
    peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
    allocated = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"FIT rank {os.environ.get('RANK', '0')}: one step of {2 * n} worst-case rows "
          f"(prompts up to {rl['max_input_tokens']} + {rl['max_tokens']} tokens) per rank in {seconds:.0f} s, "
          f"peak reserved {peak:.1f} GiB, peak allocated {allocated:.1f} GiB", flush=True)
    if args.probe_model:
        # the sampling phase beside the trainer's resident state, as between the loop's steps
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if rank0:
            with open(marks, "a") as f:
                f.write(f"{time.time():.3f} probe\n")
            (root / "PROBE").write_text(json.dumps({"model": args.probe_model, "seconds": args.probe_seconds}))
        for s in range(services):
            wait_for(root / f"PROBED-s{s}", root / "STOP")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if rank0:
            with open(marks, "a") as f:
                f.write(f"{time.time():.3f} end\n")
            for f in [root / "PROBE", *root.glob("PROBED-s*")]:
                f.unlink()
    return 0


def first_step_failed(run_root: Path) -> bool:
    """Whether an iteration's first step failed its gate (iter-*/FIRST_STEP_FAILED, written by
    either loop; the checkpoints after it trained on those rollouts), the latest one's FATAL
    line printed."""
    failed = sorted(run_root.glob("iter-*/FIRST_STEP_FAILED"))
    if failed:
        print(f"FATAL {failed[-1]}: {failed[-1].read_text().strip()}", flush=True)
    return bool(failed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-root", required=True, help="the iteration dirs (the services' --run-root)")
    parser.add_argument("--output-dir", required=True, help="the trainer's checkpoints")
    parser.add_argument("--handoff", required=True, help="where the weights for the services are written")
    parser.add_argument("--keep-dir", required=True, help="the kept students")
    parser.add_argument("--services", type=int, default=0, help="sampler services (default: one per rank)")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--probe-model", default=None, help="--fit: the export the services' sampling probe loads")
    parser.add_argument("--probe-seconds", type=float, default=120.0, help="--fit: the probe's decode before its abort")
    parser.add_argument("--fit-rows", default=None, help="--fit: sampled rows whose real text fills the worst-case rows")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    rl = rr.rl_settings(cfg)
    assert rl["sampler"] == "sglang" and not rl.get("diagnostic_every"), (
        "the colocated loop: rl.sampler sglang, no gradient diagnostic")
    if args.fit:
        return fit_main(args, cfg, rl)
    if first_step_failed(Path(args.run_root)):  # the staged loop refuses every later pass too
        return 4
    tcfg, steps = training_config(cfg, rl, int(os.environ.get("WORLD_SIZE", "1")), args.output_dir, args.wandb)
    trainer, collator, configured, resume = build(tcfg)
    run = Run(args, tcfg, rl, trainer, collator, configured, steps)
    loader = Iterations(run, trainer.args.gradient_accumulation_steps)
    trainer.get_train_dataloader = lambda: loader
    trainer.add_callback(Gate(run))
    trainer.train(resume_from_checkpoint=resume)
    run.join()
    if first_step_failed(Path(args.run_root)):
        return 4
    if run.rank0:
        print(f"RL LOOP DONE: {trainer.state.global_step // steps} iterations, checkpoint-{trainer.state.global_step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
