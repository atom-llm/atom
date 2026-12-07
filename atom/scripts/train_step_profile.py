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
"""One optimizer step of each extend arm on one GPU under torch.profiler: where the
students (mw = RefMem; sw = one-shot, the memory arm's path with the gate only) spend
a GoLongRL step against dense.

    python scripts/train_step_profile.py --out <dir> --pool <jsonl> --mw <student> --sw <student>
        [--arms dense,sw,mw] [--layers 2,4]

Each arm runs its config (configs/qwen3_4b_rl_<arm>_160k.yaml: dense trains the
unchunked tree step, the students the chunked group step with the exact carry
gradient) through scripts/rl_persistent.py's trainer: FSDP on one rank, activation
checkpointing, the optimizer step. The group: the longest pool prompt of at most
rl.max_input_tokens tokens and rl.samples_per_prompt answers of --answers lengths,
cut from the prompt's own tokens. Eviction follows the content, so the prompt is
always a pool prompt and the students are the trained ones (--mw, --sw): the model is
the first L decoder layers at full width of the base model (dense) or of the arm's
student, its trained gate and scorer as they are; each layer count runs in its own
process for three steps of the group's shape: the first compiles, the second is timed
without the profiler, the third runs under torch.profiler
(atom.extend_profile.step_breakdown: device seconds by category and phase). From two
layer counts L1 < L2: per decoder layer = (T(L2) - T(L1)) / (L2 - L1),
fixed = T(L1) - L1 * per layer, and the 36-layer step = fixed + 36 * per layer, an
extrapolation (one GPU, nothing sharded).

A student run's first step also counts its tiled attention's hard-dead tiles
(atom.tiled_attention.count_dead_tiles on the evaluation rule's table: per tile shape the share
of the kernels' tiles whose keys are all hard-masked or unseen, and of carried key reads
hard-masked): one "INFO TILE CENSUS" line per run.

The profiled step also records its allocations (CUDA): the device's memory live at its
high-water mark by allocating site (atom.extend_profile.peak_census, the allocator's trace of the
step replayed to its peak: the step's own, as one site what was allocated before it, and as
another the step's allocations without a Python frame), per run and per decoder layer. A census
whose total is more than PEAK_CENSUS_GAP_GIB from the step's peak, or whose trace frees a block it
never held, fails its run (its sites are still printed).

--lengths n1,n2,..: the memory sweep instead: per length the longest pool prompt of at most
that many tokens with the same answers, two steps per run (the second profiled), and the arm
"control" (the mw student with eviction off: gate and scorer zero, CR 1) allowed; per arm and
prompt the peak per decoder layer and per group token, the compression each run reached, each
arm's slope (least squares of the per-layer bytes over the group's tokens) and the census per
decoder layer at the longest prompt. With one layer count (--layers 36: the whole model) no step
is profiled: per arm and prompt the second step's whole peak and wall, the slopes over the
group's tokens. --census profiles it: three steps per run, the second timed for those tables, the
third profiled: its device seconds, its census at each prompt, and each site's growth from the
shortest prompt to the longest (no difference over layer counts). A run that ends on the device's
memory is its cell's "OOM" ("STEP .. OOM"), not a failure. Rows longer than the model's native
positions take the GoLong evaluation's YaRN factor (atom.eval.golong.SPECS: the smallest that
covers the row), and a dense row above the tree budget raises the budget to the row.

--arms memagent (the sweep only, on its own): the MemAgent arm (configs/qwen3_4b_rl_memagent_160k.yaml,
scripts/rl_memagent.py) on the base model. The same pool prompt per length, as rl.samples_per_prompt
conversations of it written the way the arm's build stage writes them: a row per turn per
conversation (a memory turn per memagent.chunk tokens of the context, then the final turn), the
turn's prompt rendered by the arm's own conversation and then its completion. Nothing is sampled:
a memory turn's completion, and the memory the next turn reads, is min(memagent.memory,
memagent.turn_max_tokens) tokens of the context; the final turn's is the conversation's --answers
length, at most rl.max_tokens. One optimizer step is every turn group of the prompt (a micro-batch
per turn group, as the arm's config stage sets it), and the second step's rows are the first's
again. "group tokens" is then the tokens of all the rows of one step, what the conversations share
counted in every row; the RoPE scaling and tree budget rules read the longest row, not the prompt.

Lines: "STEP <arm> layers <L> PASS|FAIL", INFO tables, "STEP PROFILE DONE" or
"STEP PROFILE FAILED: <runs>".
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ANSWERS = "1024,1536,2048,2560,3072,3584,4096,4096,4608,5120,6144,7168,8192,10240,12288,16384"
STEPS, PROFILED = 3, 3  # steps per run, the profiled one (the one before it is timed without the profiler)
FULL_LAYERS = 36


def arm_config(arm: str, overrides: list[str]) -> dict:
    """The arm's config with ``--set key.path=value`` overrides (YAML values); "control": the mw arm's."""
    cfg = yaml.safe_load((ROOT / "configs" / f"qwen3_4b_rl_{'mw' if arm == 'control' else arm}_160k.yaml").read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        node = cfg
        for part in path:
            node = node[part]
        node[last] = yaml.safe_load(value)
    return cfg


def pick_prompt(pool: Path, tokenizer, max_tokens: int) -> tuple[list[int], str, dict]:
    """The longest pool prompt of at most ``max_tokens`` tokens, rendered as the sampler
    renders it (eviction follows the content: only a pool prompt measures a student), its
    name and its pool row."""
    import rl_data

    best = None
    with open(pool) as f:
        for line in f:
            n = int(re.search(r'"prompt_tokens": (\d+)', line).group(1))
            if n <= max_tokens and (best is None or n > best[0]):
                best = (n, line)
    if best is None:
        raise SystemExit(f"FATAL no pool prompt of at most {max_tokens} tokens in {pool}")
    row = json.loads(best[1])
    return rl_data.prompt_ids(tokenizer, row["messages"]), f"pool {row['id']}", row


def write_rows(directory: Path, prompt: list[int], answers: list[int], groups: int) -> None:
    """``groups`` groups of the prompt and its answers (the prompt's tokens from a
    per-answer offset), with rollout targets, as rl_persistent's fit writes them."""
    import rl_rollout as rr

    from atom import rollout_targets as rt

    rng = np.random.default_rng(0)
    rows, ids = [], np.asarray(prompt)
    for g in range(groups):
        for j, n in enumerate(answers):
            answer = ids[(np.arange(n) + 7919 * (j + len(answers) * g)) % len(ids)].tolist()
            full = prompt + answer
            rt.write_row(directory / "targets", rt.row_key(full), np.arange(len(prompt), len(full)),
                         -rng.random(n), 1.0 if j % 2 else -1.0)
            rows.append({"id": f"g{g}#{j}", "source": "profile", "token_ids": full, "completion_start": len(prompt),
                         "reward": float(j % 2), "advantage": 1.0 if j % 2 else -1.0})
    rr._write_jsonl_atomic(rows, directory / "rows.jsonl")


def _written_memory(tokenizer, context: np.ndarray, size: int, offset: int) -> list[int]:
    """``size`` tokens of the context from about ``offset`` that a memory turn can have written:
    the memory a conversation keeps of their text (stripped, encoded again) is these tokens. A
    stretch of the context whose text does not encode back to its tokens is stepped over, ``size``
    tokens at a time."""
    for jump in range(0, len(context), size):
        for shift in range(64):
            window = context[(np.arange(2 * size) + offset + jump + shift) % len(context)].tolist()
            ids = tokenizer.encode(tokenizer.decode(window).strip(), add_special_tokens=False)[:size]
            text = tokenizer.decode(ids)
            if len(ids) == size and "</think>" not in text and tokenizer.encode(text.strip(), add_special_tokens=False) == ids:
                return ids
    raise SystemExit(f"FATAL no {size} tokens of the prompt that decode and encode to themselves")


def write_memagent_rows(directory: Path, cfg: dict, row: dict, tokenizer, answers: list[int], steps: int) -> dict:
    """The MemAgent arm's rows of one pool row, ``steps`` times, with rollout targets, in the layout
    of rl_memagent's build stage: a group per turn (the conversations' rows in sample order), the
    turns in order; each row the turn's prompt as the arm's conversation renders it, then its
    completion (a memory turn's: the memory the next turn reads, cut from the context; the final
    turn's: the conversation's answer length within the final budget, cut from the context).
    Returns the turn groups of a step, its tokens, the longest row, the longest completion and
    the most tokens a turn group packs as one tree (what its rows share once)."""
    import rl_memagent as ma
    import rl_rollout as rr

    from atom import rollout_targets as rt

    rl, ct = cfg["rl"], cfg["chunked_training"]
    m, n = ma.settings(cfg, rl), rl["samples_per_prompt"]
    # the arm's config stage: a micro-batch is a turn group
    assert ct.get("shared_prompt_groups") == n and ct.get("shared_prompt_prefix") and (
        cfg["hf_trainer"]["per_device_train_batch_size"] == n), "a micro-batch is a turn group"
    eos = set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    rng = np.random.default_rng(0)
    groups = None
    for j, size in enumerate(answers):
        c = ma.Turns(0, row, tokenizer, m, dict(rl["chat_template_kwargs"]), eos=eos)
        context = np.asarray(c.ids)
        groups = groups or [[] for _ in range(c.chunks + 1)]
        for t, group in enumerate(groups):
            prompt, budget = c.next_ids()
            if t < c.chunks:
                ids = _written_memory(tokenizer, context, min(m.memory, budget), 7919 * (j + n * t))
            else:
                ids = context[(np.arange(min(size, budget)) + 7919 * j) % len(context)].tolist()
            c.take({"text": tokenizer.decode(ids), "output_tokens": len(ids), "input_tokens": len(prompt), "finish": "length",
                    "completion_ids": ids, "logprobs": (-rng.random(len(ids))).tolist()})
            assert t == c.chunks or c.memory == tokenizer.decode(ids), "the next turn reads the memory this one wrote"
            assert len(prompt) + len(ids) <= m.max_model_len, (len(prompt) + len(ids), m.max_model_len)
            group.append(({"id": f"#{j}@{t}", "source": "profile", "token_ids": prompt + ids, "completion_start": len(prompt),
                           "reward": float(j % 2), "advantage": 1.0 if j % 2 else -1.0}, c.records[-1]["logprobs"]))
        assert c.done
    written = set()  # rows with the same tokens share their targets
    for group in groups:
        for r, logp in group:
            key = rt.row_key(r["token_ids"])
            if key not in written:
                written.add(key)
                rt.write_row(directory / "targets", key, np.arange(r["completion_start"], len(r["token_ids"])),
                             np.asarray(logp), r["advantage"])
    rr._write_jsonl_atomic([{**r, "id": f"g{g}{r['id']}"} for g in range(steps) for group in groups for r, _ in group],
                           directory / "rows.jsonl")
    lengths = [[len(r["token_ids"]) for r, _ in group] for group in groups]
    trees = []
    for group, sizes in zip(groups, lengths):
        start = min(r["completion_start"] for r, _ in group)
        heads = np.asarray([r["token_ids"][:start] for r, _ in group])
        shared = int(np.cumprod((heads == heads[0]).all(axis=0)).sum())  # the tree step's common prefix
        trees.append(shared + sum(size - shared for size in sizes))
    return {"groups": len(groups), "tokens": sum(map(sum, lengths)), "longest": max(map(max, lengths)), "tree": max(trees),
            "answer": max(len(r["token_ids"]) - r["completion_start"] for group in groups for r, _ in group)}


def _truncated(config, layers: int):
    config.num_hidden_layers = layers
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:layers]
    return config


def load_arm_model(cfg: dict, source: str, layers: int | None = None):
    """``source`` as the arm's trainer loads it: the config's dms settings over the checkpoint's
    own (a saved student does not name the arm's path), in bf16; ``layers``: its first decoder
    layers only."""
    from models.qwen3.configuration_qwen3_atom import Qwen3ConfigAtom
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    dms_kwargs = {k if k.startswith("dms_") else f"dms_{k}": v for k, v in cfg["dms"].items()
                  if k not in ("initial_cr", "final_cr", "final_step")}
    config = Qwen3ConfigAtom.from_pretrained(source, **dms_kwargs)
    return Qwen3ForCausalLMAtom.from_pretrained(source, config=config if layers is None else _truncated(config, layers),
                                               dtype=torch.bfloat16)


def build_models(cfg: dict, source: str, layers: list[int], out: Path, eviction: bool = True) -> dict[int, Path]:
    """The first max(layers) decoder layers of ``source`` (the base model, or the arm's
    trained student with its gate and scorer) as the arm's eviction model, saved under
    out/L<max>; each smaller layer count a config beside links to its weights.
    ``eviction`` off (the control): gate and scorer zero, so every key is kept."""
    from models.qwen3.configuration_qwen3_atom import Qwen3ConfigAtom

    top = max(layers)
    model = load_arm_model(cfg, source, top)
    if not eviction:  # the keep logit is the initial bias alone
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.dms_proj_alpha.weight.zero_()
                if layer.self_attn.dms_proj_alpha.bias is not None:
                    layer.self_attn.dms_proj_alpha.bias.zero_()
                if layer.self_attn.dms_multi_window_qk_scorer is not None:
                    layer.self_attn.dms_multi_window_qk_scorer.zero_()
    dirs = {top: out / f"L{top}"}
    model.save_pretrained(dirs[top])
    for count in sorted(set(layers) - {top}):
        dirs[count] = out / f"L{count}"
        dirs[count].mkdir(parents=True, exist_ok=True)
        for f in dirs[top].iterdir():
            if f.name != "config.json" and not (dirs[count] / f.name).exists():
                (dirs[count] / f.name).symlink_to(f.resolve())
        _truncated(Qwen3ConfigAtom.from_pretrained(dirs[top]), count).save_pretrained(dirs[count])
    return dirs


def yarn_factor(length: int, native: int) -> float | None:
    """The RoPE scaling of rows of ``length`` tokens: none within the model's ``native``
    positions, else the smallest of the GoLong evaluation's YaRN factors that covers them."""
    from atom.eval.golong import SPECS

    if length <= native:
        return None
    factors = sorted({rope["factor"] for _horizon, rope, _judged in SPECS.values() if rope})
    covering = [f for f in factors if f * native >= length]
    if not covering:
        raise SystemExit(f"FATAL rows of {length} tokens: beyond YaRN {factors[-1]:g} over {native} positions")
    return covering[0]


def run_config(cfg: dict, model_dir: Path, base: str, max_length: int, answer: int, run_dir: Path,
               steps: int = STEPS, native: int | None = None, step_groups: int = 1) -> dict:
    """The arm's config for one run: its model, rows of at most ``max_length`` tokens
    (answers of at most ``answer``), ``step_groups`` groups per optimizer step (one; the
    MemAgent arm: a prompt's turn groups, a micro-batch each), the profile json. Rows
    beyond the model's ``native`` positions: YaRN (yarn_factor); a dense row above the tree
    budget: the budget raised to the row, so the step is attempted."""
    out = copy.deepcopy(cfg)
    out["model"].update(name=str(model_dir), tokenizer_name=base)
    factor = yarn_factor(max_length, native) if native else None
    if factor:
        out["model"]["rope_scaling"] = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": native}
        # the loop's checks allow RoPE scaling under its own sampler only; no run here samples
        out["rl"].update(rope_factor=factor, sampler="atom")
    budget = out["chunked_training"].get("tree_token_budget") or 0
    if budget and max_length > budget:
        out["chunked_training"]["tree_token_budget"] = max_length
    out["data"]["max_length"] = max_length
    n = out["rl"]["samples_per_prompt"]
    groups = steps * step_groups
    out["rl"].update(groups=groups, min_groups=groups, global_batch=n * step_groups, iterations=1, max_model_len=max_length,
                     max_input_tokens=max_length - answer, max_tokens=answer,
                     prompts_per_round=max(out["rl"]["prompts_per_round"], groups))
    out["experiment"] = {**(out.get("experiment") or {}), "profile_json": str(run_dir / "profile.json")}
    return out


def run_env(cfg: dict, group_tokens: int, steps: int, profiled: bool = True) -> dict:
    """The run's environment: the last step profiled (``profiled``). A dense group above the tree
    budget trains as several trees, each with its own backward: the compiled core cannot trace
    the second under FSDP with mixed precision (atom.core._compile_unless_disabled), so that run
    takes the core eager."""
    env = {"ATOM_TORCH_PROFILE_STEP": str(steps if profiled else 0)}
    budget = cfg["chunked_training"].get("tree_token_budget") or 0
    if budget and group_tokens > budget:
        env["ATOM_DISABLE_CORE_COMPILE"] = "1"
    return env


def tile_census_callback():
    """A callback holding the tiled attention's hard-dead tile census
    (atom.tiled_attention.TILE_CENSUS) over the run's first step, the one that compiles, neither
    timed nor profiled; its counts in ``.counts``."""
    from transformers import TrainerCallback

    from atom import tiled_attention

    class TileCensusFirstStep(TrainerCallback):
        def __init__(self):
            self.counts = {}

        def on_train_begin(self, args, state, control, **kwargs):
            tiled_attention.TILE_CENSUS = self.counts

        def on_step_end(self, args, state, control, **kwargs):
            tiled_attention.TILE_CENSUS = None

    return TileCensusFirstStep()


def census_line(name: str, census: dict) -> str | None:
    """INFO line of a run's hard-dead tile census (None without tiled attention calls): per tile
    shape the share of the visited tiles whose every key is hard-masked or unseen (a skip would
    leave the forward bit for bit and spare the tile's dQ, dK and dV products), and the share
    of carried key reads that are hard-masked (what grouping the carry by eviction could make
    skippable)."""
    parts = [f"{prefix} tiles {census[f'{prefix} dead tiles'] / census[f'{prefix} tiles']:.2%} dead "
             f"of {census[f'{prefix} tiles']:,}" for prefix in ("forward", "key side") if census.get(f"{prefix} tiles")]
    if not parts:
        return None
    reads = census.get("forward carried key reads", 0)
    if reads:
        parts.append(f"carried key reads {census['forward carried dead key reads'] / reads:.2%} hard-masked of {reads:,}")
    return f"INFO TILE CENSUS {name} (first step, hard table): " + "; ".join(parts)


def child(run_dir: Path) -> int:
    """One run (in its own process, ATOM_TORCH_PROFILE_STEP set): rl_persistent's
    trainer on the run's rows, three steps; writes result.json."""
    import rl_persistent
    import rl_rollout as rr

    from atom.extend_profile import ExtendProfileCallback
    from atom.rollout_targets import RolloutTargets

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    rl = rr.rl_settings(cfg)
    tcfg, steps = rl_persistent.training_config(cfg, rl, 1, str(run_dir / "out"), wandb=False)
    # a micro-batch per group: one group a step, or the MemAgent arm's turn groups of a prompt
    accumulation = cfg["rl"]["global_batch"] // cfg["rl"]["samples_per_prompt"] if "memagent" in cfg else 1
    assert steps * accumulation == cfg["rl"]["groups"] and tcfg["hf_trainer"]["gradient_accumulation_steps"] == accumulation, (
        steps, tcfg["hf_trainer"])
    tcfg["hf_trainer"].update(save_strategy="no", report_to=[], resume_from_checkpoint=None)
    if not torch.cuda.is_available():  # CPU runs: no FSDP, fp32
        tcfg["hf_trainer"].pop("fsdp", None)
        tcfg["hf_trainer"].update(use_cpu=True, bf16=False)
    trainer, collator, configured, _ = rl_persistent.build(tcfg)
    # the rows and their dataset caches, shared by the runs (one at a time)
    dataset, targets_dir = rl_persistent.iteration_dataset(tcfg, run_dir.parent / "rows", configured, rank0=True)
    collator.rollout_targets = RolloutTargets(targets_dir)
    trainer.train_dataset = dataset
    census = tile_census_callback()
    trainer.add_callback(census)
    trainer.train()
    callback = next(c for c in trainer.callback_handler.callbacks if isinstance(c, ExtendProfileCallback))
    assert callback.breakdown is not None or os.environ["ATOM_TORCH_PROFILE_STEP"] == "0", "the profiled step left no breakdown"
    logged = [h for h in trainer.state.log_history if "gl_dms_simulated_attention_cr" in h]
    result = {
        "step_wall_s": callback.step_wall_s, "peak_allocated_gib": callback.peak_gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "breakdown": callback.breakdown,
        "peak_census": callback.peak_census,
        "census_gap_gib": callback.census_gap_gib, "census_events": callback.census_events,
        "census_unmatched": callback.census_unmatched,
        "steps": steps, "profiled_step": int(os.environ["ATOM_TORCH_PROFILE_STEP"]),
        "tile_census": {name: int(value) for name, value in census.counts.items()},
        "logs": {k: v for k, v in (logged[-1] if logged else {}).items()
                 if k in ("gl_dms_simulated_attention_cr", "gl_dms_memory_reads_loss", "gl_dms_ever_carried_frac",
                          "gl_dms_exact_keep_mismatch")},
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    return 0


def quantities(result: dict) -> dict:
    """A run's reported quantities: device seconds by row (summing to the attributed
    total, then two of-which rows), the busy total, the timed wall, peak memory."""
    from atom.extend_profile import BREAKDOWN_COLUMNS, BREAKDOWN_ROWS

    table = result["breakdown"]["table"]
    loop = [c for c in BREAKDOWN_COLUMNS if c != "sweep"]
    rows = {"attention fwd": sum(table["attention"][c] for c in loop if c != "backward"),
            "attention bwd": table["attention"]["backward"]}
    for row in BREAKDOWN_ROWS[1:]:
        rows[row] = sum(table[row][c] for c in loop)
    rows["exact-carry sweep (extra fwd)"] = sum(table[r]["sweep"] for r in BREAKDOWN_ROWS)
    rows["= attributed"] = sum(sum(table[r].values()) for r in BREAKDOWN_ROWS)
    rows["of which ckpt recompute"] = sum(table[r]["ckpt"] for r in BREAKDOWN_ROWS)
    rows["of which outside the loop"] = sum(table[r]["other"] for r in BREAKDOWN_ROWS)
    rows["device busy"] = result["breakdown"]["busy_s"]
    profiled = result.get("steps", PROFILED)
    rows["step wall (no profiler)"] = result["step_wall_s"][profiled - 2]
    rows["peak allocated GiB"] = result["peak_allocated_gib"][profiled - 1]
    rows["peak reserved GiB"] = result["peak_reserved_gib"]
    return rows


def table(title: str, columns: dict, ratios: bool) -> list[str]:
    """INFO lines: one row per quantity, one column per entry of ``columns``
    ({name: quantities}); with ``ratios``, each student column over dense."""
    names = list(columns)
    extra = [n for n in names if n != "dense"] if ratios and "dense" in columns else []
    head = "".join(n.rjust(11) for n in names) + "".join(f"{n}/dense".rjust(11) for n in extra)
    lines = [f"INFO {title}", "INFO " + "".ljust(32) + head]
    for row in next(iter(columns.values())):
        values = "".join(f"{columns[n][row]:11.3f}" for n in names)
        values += "".join(f"{columns[n][row] / columns['dense'][row]:11.2f}" if columns["dense"][row] else "".rjust(11)
                          for n in extra)
        lines.append("INFO " + row.ljust(32) + values)
    return lines


def run_line(name: str, arm: str, result: dict) -> str:
    """INFO line of one run: its step walls and the compression it reached."""
    logs = result["logs"]
    reads = logs.get("gl_dms_memory_reads_loss")
    walls = [round(w, 1) for w in result["step_wall_s"]]
    return (f"INFO STEP {name} on {result['device']}: step walls {walls} s, "
            f"CR simulated {logs.get('gl_dms_simulated_attention_cr', float('nan')):.2f}"
            + (f", eval-rule reads {reads:.4f} (CR {1 / reads:.2f})" if arm != "dense" and reads else "")
            + (f", ever carried {logs['gl_dms_ever_carried_frac']:.3f}" if "gl_dms_ever_carried_frac" in logs else "")
            + (f", keep mismatches {logs['gl_dms_exact_keep_mismatch']:.0f}" if "gl_dms_exact_keep_mismatch" in logs else ""))


def report(results: dict, arms: list[str], layers: list[int]) -> list[str]:
    """INFO lines: each run's CR and wall, the measured table, and with two layer
    counts per arm the per-layer and 36-layer tables."""
    lines = [run_line(f"{arm} layers {count}", arm, result) for (arm, count), result in results.items()]
    lines += [line for (arm, count), result in results.items()
              if (line := census_line(f"{arm} layers {count}", result.get("tile_census", {})))]
    measured = {f"{arm} L{count}": quantities(r) for (arm, count), r in results.items()}
    if measured:
        lines += table("measured: device seconds of the profiled step (one group), wall and memory", measured, False)
    pairs = [arm for arm in arms if all((arm, count) in results for count in layers[:1] + layers[-1:])]
    if len(layers) >= 2 and pairs:
        low, high = layers[0], layers[-1]
        per, full = {}, {}
        for arm in pairs:
            a, b = quantities(results[(arm, low)]), quantities(results[(arm, high)])
            per[arm] = {k: (b[k] - a[k]) / (high - low) for k in a}
            full[arm] = {k: a[k] + (FULL_LAYERS - low) * per[arm][k] for k in a}
        lines += table(f"per decoder layer: (T({high}) - T({low})) / {high - low}", per, True)
        lines += table(f"EXTRAPOLATED to {FULL_LAYERS} layers: T({low}) + {FULL_LAYERS - low} x per layer "
                       "(one GPU, nothing sharded)", full, True)
    lines += census_lines(results, layers)
    return lines


def _slope(points: list) -> float:
    """Least squares of the points' second entry over their first (nan below two points)."""
    if len(points) < 2:
        return float("nan")
    xs, ys = zip(*points)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in points) / max(sum((x - mx) ** 2 for x in xs), 1e-30)


def whole_model_lines(results: dict, arms: list[str], tokens: dict[int, int], count: int, oom=frozenset()) -> list[str]:
    """INFO tables of the sweep at one layer count: per arm and prompt the last unprofiled step's
    peak allocated (GiB, and B per group token) and its wall (s), each with the arm's slope over
    the group's tokens; "OOM" where the run ended on the device's memory. With a profiled step
    (--census): per run its device seconds, its census at the step's peak (GiB), and per arm each
    site's growth per group token per decoder layer from the shortest prompt to the longest."""
    head = "INFO " + "group tokens".ljust(12) + "".join(f"{t:>22}" for t in tokens.values())
    lines = []
    for title, key, unit, scale in ((f"memory sweep at {count} layers: peak allocated, GiB (B per group token)",
                                     "peak_allocated_gib", "B/token", 2**30),
                                    (f"time sweep at {count} layers: step wall, s (us per group token)",
                                     "step_wall_s", "us/token", 1e6)):
        lines += [f"INFO {title}", head + f"   slope {unit}"]
        for arm in arms:
            points, cells = [], []
            for n, group in tokens.items():
                r = results.get((arm, n, count))
                if r is None:
                    cells.append(("OOM" if (arm, n, count) in oom else "failed").rjust(22))
                    continue
                value = r[key][r["steps"] - (2 if r.get("profiled_step") else 1)]
                points.append((group, value * scale))
                cells.append(f"{value:10.3f} ({value * scale / group:8.0f})")
            lines.append("INFO " + arm.ljust(12) + "".join(cells) + f"   {_slope(points):20.0f}")
    profiled = {(arm, n): r for (arm, n, _count), r in results.items() if r.get("breakdown")}
    if profiled:
        lines += table(f"measured at {count} layers: device seconds of the profiled step (one group), wall and memory",
                       {f"{arm} {n}": quantities(r) for (arm, n), r in profiled.items()}, False)
    for (arm, n), r in profiled.items():
        if r.get("peak_census"):
            lines.append(f"INFO peak census {arm} length {n} L{count} (step peak {r['peak_allocated_gib'][-1]:.2f} GiB, "
                         f"{r['census_events']} trace entries): " + shown_census(r["peak_census"]))
    shortest, longest = min(tokens, key=tokens.get), max(tokens, key=tokens.get)
    for arm in arms:
        ends = [dict(results.get((arm, n, count), {}).get("peak_census") or []) for n in (shortest, longest)]
        if all(ends) and tokens[longest] > tokens[shortest]:
            scale = 2**30 / (tokens[longest] - tokens[shortest]) / count
            growth = {site: (ends[1].get(site, 0.0) - ends[0].get(site, 0.0)) * scale for site in {**ends[0], **ends[1]}}
            ranked = sorted((item for item in growth.items() if abs(item[1]) >= 10), key=lambda item: -item[1])
            lines.append(f"INFO peak census {arm} B per group token per decoder layer ({count} layers, length {shortest} to "
                         f"{longest}): " + "; ".join(f"{site} {value:.0f}" for site, value in ranked))
    return lines


def sweep_lines(results: dict, arms: list[str], tokens: dict[int, int], layers: list[int], oom=frozenset()) -> list[str]:
    """INFO lines of the memory sweep (``tokens``: each prompt's group tokens, prompt and
    answers): each run's compression, then per arm and prompt the peak per decoder layer
    (T(L2) - T(L1)) / (L2 - L1) in GiB and per group token, each arm's slope (least squares
    of the per-layer bytes over the group's tokens), the census per decoder layer at the
    longest prompt and each census site's growth per group token per decoder layer between
    the shortest and the longest prompt. One layer count: whole_model_lines instead of the
    per-layer tables."""
    low, high = layers[0], layers[-1]
    lines = [run_line(f"{arm} length {n} layers {count}", arm, r) for (arm, n, count), r in results.items()]
    lines += [line for (arm, n, count), r in results.items()
              if (line := census_line(f"{arm} length {n} layers {count}", r.get("tile_census", {})))]
    if low == high:
        return lines + whole_model_lines(results, arms, tokens, low, oom)
    lines += ["INFO memory sweep: peak allocated per decoder layer, GiB (B per group token)",
              "INFO " + "group tokens".ljust(12) + "".join(f"{t:>22}" for t in tokens.values())
              + "   slope B/token/layer"]
    for arm in arms:
        points, cells = [], []
        for n, group in tokens.items():
            a, b = results.get((arm, n, low)), results.get((arm, n, high))
            if a is None or b is None:
                cells.append("failed".rjust(22))
                continue
            per = (b["peak_allocated_gib"][b["steps"] - 1] - a["peak_allocated_gib"][a["steps"] - 1]) / (high - low)
            points.append((group, per * 2**30))
            cells.append(f"{per:10.3f} ({per * 2**30 / group:8.0f})")
        lines.append("INFO " + arm.ljust(12) + "".join(cells) + f"   {_slope(points):20.0f}")
    longest, shortest = max(tokens, key=tokens.get), min(tokens, key=tokens.get)
    lines += census_lines({(arm, count): r for (arm, n, count), r in results.items() if n == longest}, layers)
    for arm in arms:
        # which sites grow with the prompt: each site's bytes per decoder layer at the longest
        # prompt minus at the shortest, over the tokens between them
        ends = [census_per_layer({count: results.get((arm, n, count), {}) for count in (low, high)}, low, high)
                for n in (shortest, longest)]
        if all(ends) and tokens[longest] > tokens[shortest]:
            slopes = {site: (ends[1].get(site, 0.0) - ends[0].get(site, 0.0)) * 2**30 / (tokens[longest] - tokens[shortest])
                      for site in {**ends[0], **ends[1]}}
            ranked = sorted((item for item in slopes.items() if abs(item[1]) >= 50), key=lambda item: -item[1])
            lines.append(f"INFO peak census {arm} B per group token per decoder layer: "
                         + "; ".join(f"{site} {value:.0f}" for site, value in ranked))
    return lines


def shown_census(census: list) -> str:
    """A run's census as printed: its total and its largest sites (GiB), the others as "(the rest)"."""
    from atom.extend_profile import PEAK_CENSUS_SITES

    sites = [tuple(item) for item in census[1:]]
    rest = sum(gib for _site, gib in sites[PEAK_CENSUS_SITES:])
    shown = [tuple(census[0])] + sites[:PEAK_CENSUS_SITES] + ([("(the rest)", rest)] if rest else [])
    return "; ".join(f"{site} {gib:.2f}" for site, gib in shown)


def census_per_layer(by_count: dict, low: int, high: int) -> dict:
    """Each census site's GiB per decoder layer from the runs at two layer counts ({} without both)."""
    a, b = (dict(by_count.get(n, {}).get("peak_census") or []) for n in (low, high))
    if not (a and b and high > low):
        return {}
    return {site: (b.get(site, 0.0) - a.get(site, 0.0)) / (high - low) for site in {**a, **b}}


def census_lines(results: dict, layers: list[int]) -> list[str]:
    """INFO lines: the memory live at the profiled step's high-water mark by allocating site (GiB), per
    run, and per decoder layer from the two layer counts (sites over 0.05 GiB)."""
    lines = []
    for (arm, count), result in results.items():
        if result.get("peak_census"):
            lines.append(f"INFO peak census {arm} L{count}: " + shown_census(result["peak_census"]))
    low, high = layers[0], layers[-1]
    for arm in dict.fromkeys(arm for arm, _count in results):
        per = census_per_layer({n: results.get((arm, n), {}) for n in (low, high)}, low, high)
        if per:
            ranked = sorted((item for item in per.items() if abs(item[1]) > 0.05), key=lambda item: -item[1])
            lines.append(f"INFO peak census {arm} per decoder layer: "
                         + "; ".join(f"{site} {gib:.2f}" for site, gib in ranked))
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="the runs' directories, logs and the rows")
    parser.add_argument("--arms", default="dense,sw,mw")
    parser.add_argument("--layers", default="2,4", help="decoder layer counts, ascending")
    parser.add_argument("--answers", default=ANSWERS, help="the answers' lengths, one per sample of the group")
    parser.add_argument("--mw", default=None, help="the trained mw student (the arms mw and control)")
    parser.add_argument("--sw", default=None, help="the trained sw student")
    parser.add_argument("--pool", default=None, help="default: the config's rl.pool")
    parser.add_argument("--prompt-tokens", type=int, default=0, help="default: the config's rl.max_input_tokens")
    parser.add_argument("--set", action="append", default=[], help="key.path=value on every arm's config")
    parser.add_argument("--lengths", default=None, help="the memory sweep: per length the longest pool prompt within it")
    parser.add_argument("--census", action="store_true",
                        help="the sweep at one layer count: three steps per run, the third profiled with its census")
    parser.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        return child(Path(args.child))
    from transformers import AutoTokenizer

    from atom.extend_profile import PEAK_CENSUS_GAP_GIB

    arms, layers = args.arms.split(","), sorted(int(x) for x in args.layers.split(","))
    memagent = "memagent" in arms
    if memagent and (len(arms) > 1 or not args.lengths):
        raise SystemExit("FATAL the memagent arm: --lengths, and no other arm beside it (its rows are its own)")
    whole = bool(args.lengths) and len(layers) == 1
    if args.census and not whole:
        raise SystemExit("FATAL --census: the sweep at one layer count (--lengths, --layers <count>)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = {arm: arm_config(arm, args.set) for arm in arms}
    rl = cfgs[arms[0]]["rl"]
    base = rl["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base)
    students = {"mw": args.mw, "sw": args.sw, "control": args.mw}
    missing = [arm for arm in arms if arm not in ("dense", "memagent") and not students.get(arm)]
    if missing:
        raise SystemExit(f"FATAL the trained student of {missing}: --mw / --sw")
    pool = Path(args.pool or rl["pool"])
    answers = [int(x) for x in args.answers.split(",")]
    assert len(answers) == rl["samples_per_prompt"], (len(answers), rl["samples_per_prompt"])
    chunk = max(c["chunked_training"]["chunk_size"] for c in cfgs.values())
    steps = 2 if args.lengths and not args.census else STEPS
    profiled = not whole or args.census  # the whole model's sweep: the second step timed, none profiled
    from transformers import AutoConfig

    native = AutoConfig.from_pretrained(base).max_position_embeddings
    limits = [int(n) for n in args.lengths.split(",")] if args.lengths else [args.prompt_tokens or rl["max_input_tokens"]]
    prompts = {}  # limit -> (ids, source, pool row), one entry per distinct pool prompt
    for n in limits:
        ids, source, row = pick_prompt(pool, tokenizer, n)
        if source not in [found for _ids, found, _row in prompts.values()]:
            prompts[n] = (ids, source, row)
    max_lengths = {n: -(-(len(ids) + max(answers)) // chunk) * chunk for n, (ids, _source, _row) in prompts.items()}
    turns = {}  # the memagent arm: limit -> a step's turn groups and sizes (write_memagent_rows)
    for n, (ids, source, row) in prompts.items():
        if memagent:
            turns[n] = t = write_memagent_rows(out / f"len-{n}" / "rows", cfgs["memagent"], row, tokenizer, answers, steps)
            max_lengths[n] = -(-t["longest"] // chunk) * chunk
            factor = yarn_factor(max_lengths[n], native)
            print(f"INFO group length {n}: prompt {len(ids)} tokens ({source}), {t['groups']} turn groups of "
                  f"{len(answers)} rows a step ({t['tokens']} tokens, the longest row {t['longest']}), rows padded to "
                  f"{max_lengths[n]}{f' (YaRN {factor:g} over {native} positions)' if factor else ''}; layers {layers} of "
                  f"{FULL_LAYERS}", flush=True)
            continue
        factor = yarn_factor(max_lengths[n], native)
        write_rows((out / f"len-{n}" if args.lengths else out) / "rows", ids, answers, steps)
        print(f"INFO group{f' length {n}' if args.lengths else ''}: prompt {len(ids)} tokens ({source}), answers "
              f"{answers} ({sum(answers)} tokens), rows padded to {max_lengths[n]}"
              f"{f' (YaRN {factor:g} over {native} positions)' if factor else ''}; layers {layers} of {FULL_LAYERS}",
              flush=True)
    lengths = list(prompts) if args.lengths else [None]
    cuda = torch.cuda.is_available()
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "1"] if cuda else [
        sys.executable]
    results, failed, oom = {}, [], set()
    for arm in arms:
        if failed and not results:  # the first run failed: the common path is broken, the others would too
            break
        try:
            dirs = build_models(cfgs[arm], students.get(arm) or base, layers, out / f"model-{arm}", arm != "control")
        except Exception as e:  # this arm's model: its runs fail, the other arms run
            failed += [f"{arm}-L{count}" for count in layers]
            print(f"STEP {arm} layers {args.layers} FAIL (model build: {type(e).__name__}: {e})", flush=True)
            continue
        if cuda:
            torch.cuda.empty_cache()
        for n in lengths:
            base_dir = out if n is None else out / f"len-{n}"
            for count in layers:
                run_dir = base_dir / f"{arm}-L{count}"
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "result.json").unlink(missing_ok=True)  # an earlier attempt's
                key = limits[0] if n is None else n
                if memagent:
                    cfg = run_config(cfgs[arm], dirs[count], base, max_lengths[key], turns[key]["answer"], run_dir, steps,
                                     native, turns[key]["groups"])
                    group = turns[key]["tree"]  # a turn group above the tree budget trains as several trees
                else:
                    cfg = run_config(cfgs[arm], dirs[count], base, max_lengths[key], max(answers), run_dir, steps, native)
                    group = len(prompts[key][0]) + sum(answers)
                (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                env = run_env(cfg, group, steps, profiled)
                with open(run_dir / "log.txt", "w") as log:
                    code = subprocess.run(launcher + [str(Path(__file__).resolve()), "--child", str(run_dir)], cwd=ROOT,
                                          env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT).returncode
                name = (f"{arm}{'' if n is None else f' length {n}'} layers {count}"
                        f"{' (eager core: several trees)' if 'ATOM_DISABLE_CORE_COMPILE' in env else ''}")
                if code == 0 and (run_dir / "result.json").exists():
                    result = json.loads((run_dir / "result.json").read_text())
                    results[(arm, count) if n is None else (arm, n, count)] = result
                    if result.get("peak_census") and (abs(result["census_gap_gib"]) > PEAK_CENSUS_GAP_GIB
                                                      or result["census_unmatched"]):
                        # the census is not the step's peak: its sites are kept, the run counts as failed
                        failed.append(f"{arm}-{'' if n is None else f'{n}-'}L{count}")
                        print(f"STEP {name} FAIL (census {result['census_gap_gib']:+.3f} GiB from the step's peak, "
                              f"{result['census_unmatched']} frees of unknown blocks in {result['census_events']} "
                              "trace entries)", flush=True)
                    else:
                        print(f"STEP {name} PASS", flush=True)
                elif n is not None and "out of memory" in (text := (run_dir / "log.txt").read_text()):
                    # the sweep's finding, not a failure: the arm does not fit the device at this length
                    oom.add((arm, n, count))
                    print("\n".join([line for line in text.splitlines() if "out of memory" in line][:2])
                          + f"\nSTEP {name} OOM (log {run_dir / 'log.txt'})", flush=True)
                else:
                    failed.append(f"{arm}-{'' if n is None else f'{n}-'}L{count}")
                    tail = (run_dir / "log.txt").read_text().splitlines()[-25:]
                    print("\n".join(tail) + f"\nSTEP {name} FAIL (exit {code}, log {run_dir / 'log.txt'})", flush=True)
                    if not results:
                        break
    if args.lengths:
        tokens = {n: turns[n]["tokens"] if memagent else len(ids) + sum(answers)
                  for n, (ids, _source, _row) in prompts.items()}
        print("\n".join(sweep_lines(results, arms, tokens, layers, oom)), flush=True)
        print("STEP PROFILE DONE" if not failed else f"STEP PROFILE FAILED: {' '.join(failed)}", flush=True)
        return 1 if failed else 0
    print("\n".join(report(results, arms, layers)), flush=True)
    print("STEP PROFILE DONE" if not failed else f"STEP PROFILE FAILED: {' '.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
