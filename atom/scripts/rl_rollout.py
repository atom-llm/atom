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
"""Rollouts for the policy-gradient extend stage (atom.rollout_targets).

One iteration = sample groups of completions from the current policy, score
them with GoLongRL's rule rewards, keep the groups whose rewards differ,
and write their rows (the sampler's own tokens) with the sampler's
log-probabilities and the group-relative advantage; the trainer then makes
one pass over the rows. Every parameter comes from the training config's
``rl`` block and its policy-gradient keys.

Stages:
  export  (training container) the policy as the sampler serves it: <out>/base,
          a bf16 directory (dense arm: a plain Qwen3, the base model's config
          and key set; mw arm: the start student's eviction model, its config and
          key set, the trained norms and eviction policy included), and for a
          trainer checkpoint <out>/adapter, the LoRA matrices as a PEFT
          adapter. The trainer computes x W + s (x A) B with W, A, B each cast
          to bf16 (FSDP param_dtype), so the sampler applies the adapter as a
          separate path rather than a merged bf16 W + s B A, whose rounding
          drops deltas below half a bf16 step
  sample  (one process per GPU shard) round r of an iteration: the next
          rl.prompts_per_round pool prompts after the cursor, n completions
          each at the policy-gradient temperature, with the sampled tokens'
          log-probabilities -> samples-r<r>-s<shard>.jsonl, and the process's
          wall time -> time-r<r>-s<shard>.json. rl.sampler atom (training image):
          the dense arm's full cache, a prompt's pages shared by its samples; the
          mw arm's own memory, the
          multi-window cache under the evaluation rule, the policy the
          trainer's evaluation-rule forward computes (the gate-only arm: the
          single-window cache, its samples sharing a prompt's decided
          memory); rl.sample_groups_per_batch prompts' completions decode as
          one batch, the processes claiming the round's batches as they free up.
          rl.sampler sglang (scripts/rl_sglang.py, the SGLang image, every
          arm): the iteration's prompts streamed in pool order, a group per
          prompt, until DAPO's selection is known, the prompts past it aborted
  reward  (training container, CPU; rl.sampler sglang) the streamed prompts'
          GoLongRL rewards as they land -> rewards-<launch>.jsonl, read by the
          samplers (the selection) and by build
  build   (training container, CPU) GoLongRL's rule rewards
          (atom.third_party.golongrl), DAPO's group filter (float32 std > 0), the
          first rl.groups informative groups in pool order, GRPO advantages
          (rl.advantage grpo) -> rows.jsonl, targets/, stats.json with per-round
          statistics; exit 3 when fewer groups are informative (sample the next
          round)
  config  the iteration's training config: rows, targets, train_samples,
          max_steps = steps per iteration x (iteration + 1), resume
  rows    (training container, CPU) every sampled completion of the prompts
          from the cursor as a training row, no reward and no selection
          -> --out: the chunked retrofit's data (chunked_training.retrofit), a
          start model's own answers to rl.max_rounds x rl.prompts_per_round
          pool prompts from rl.first_prompt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SHORTFALL = 3  # build exit code: fewer informative groups than rl.groups
RL_KEYS = ("iterations", "groups", "samples_per_prompt", "prompts_per_round", "max_rounds", "max_tokens", "max_model_len",
           "max_input_tokens", "global_batch", "pool", "pool_subset", "seed", "base_model", "rope_factor")
def check_pool_meta(rl: dict) -> None:
    """The pool was built for this config's subset and input cap (scripts/rl_data.py golongrl)."""
    meta = json.loads((Path(rl["pool"]).parent / "pool-meta.json").read_text())
    assert meta["block"] is None and meta["subset"] == rl["pool_subset"], (meta["subset"], rl.get("pool_subset"))
    assert meta["max_prompt_tokens"] == rl["max_input_tokens"], (meta["max_prompt_tokens"], rl["max_input_tokens"])


def _read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class LazyJsonl:
    """The rows of a jsonl file, each read when indexed (the line offsets in memory)."""

    def __init__(self, path):
        self.path, self.offsets, at = path, [], 0
        with open(path, "rb") as f:
            for line in f:
                if line.strip():
                    self.offsets.append(at)
                at += len(line)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, i: int) -> dict:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[i])
            return json.loads(f.readline())


def _round_done(iter_dir: Path, rnd: int) -> set:
    """The prompts of a sampling round any process has already written."""
    return {r["index"] for path in iter_dir.glob(f"samples-r{rnd}-s*.jsonl") for r in _read_jsonl(path)}


def _write_jsonl_atomic(rows, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def rl_settings(cfg: dict) -> dict:
    """The rl block and the policy-gradient keys it must agree with."""
    rl = cfg["rl"]
    missing = [k for k in RL_KEYS if k not in rl]
    assert not missing, f"rl block lacks {missing}"
    ct = cfg["chunked_training"]
    assert ct.get("policy_gradient_clip") is not None, "chunked_training.policy_gradient_clip is required"
    data = cfg["data"]
    assert data.get("one_per_window") and data.get("assistant_only_distill") and data.get("length_neutral_ce"), (
        "rollout rows train one per window, completion-only, token-level (length_neutral_ce)")
    assert rl["groups"] * rl["samples_per_prompt"] % rl["global_batch"] == 0, "rows per iteration must fill whole steps"
    assert rl["prompts_per_round"] >= rl["groups"] and rl["max_rounds"] >= 1
    assert rl["max_model_len"] <= data["max_length"], (rl["max_model_len"], data["max_length"])
    assert rl["max_input_tokens"] + rl["max_tokens"] <= rl["max_model_len"], (rl["max_input_tokens"], rl["max_tokens"])
    # GoLongRL's recipe: its rule rewards routed by each row's data_source, the first
    # rl.groups groups whose rewards differ in pool order, GRPO's group-normalised advantages
    assert rl.get("reward") == "golongrl" and rl.get("advantage") == "grpo" and rl.get("informative_only", True), (
        "rl.reward golongrl, rl.advantage grpo, informative groups only")
    assert int(rl["pool_subset"]) > 0, rl.get("pool_subset")
    top_p = float(rl.get("top_p", 1.0))
    assert 0.0 < top_p <= 1.0, top_p
    # below top_p 1 the sampler returns its raw log-probs (the full softmax): the
    # policy's own only at temperature 1
    assert top_p == 1.0 or float(ct.get("policy_gradient_temperature", 1.0)) == 1.0, (
        "rl.top_p < 1 needs policy_gradient_temperature 1", top_p)
    floor = int(rl.get("min_groups", rl["groups"]))
    assert 1 <= floor <= rl["groups"], ("rl.min_groups", floor, rl["groups"])
    keep = rl.get("keep_iterations", [])
    if rl.get("keep_every"):
        # a loadable student every rl.keep_every iterations
        assert not keep, "rl.keep_every or rl.keep_iterations"
        keep = list(range(int(rl["keep_every"]), rl["iterations"] + 1, int(rl["keep_every"])))
    assert all(isinstance(k, int) and 1 <= k <= rl["iterations"] for k in keep), keep
    arm = "dense" if ct.get("force_dense") else ct.get("arm", "mw")
    assert arm in ("dense", "mw"), f"rollouts for the dense or mw arm, not {arm}"
    # the mw arm samples with its own memory: the trainer's log-probs are the
    # sampler's under the evaluation-rule forward only
    assert arm == "dense" or ct.get("eval_rule_forward"), "the mw arm needs chunked_training.eval_rule_forward"
    # the sampler: the repo's own (atom: the mw arm's memory; the dense arm's full cache,
    # a prompt's pages shared by its samples) or SGLang (every arm: the plugin's memory,
    # or SGLang's own for the dense arm)
    sampler = rl.get("sampler", "atom")
    assert sampler in ("atom", "sglang"), ("rl.sampler", sampler)
    in_flight = int(rl.get("sglang_prompts_in_flight", 0) or 0)
    if sampler == "sglang":
        # prompts streamed in pool order until the first rl.groups informative groups are
        # known (stream_selection): GoLongRL's selection, its floor all rl.groups; the
        # model's native positions
        assert floor == rl["groups"] and in_flight >= 1 and rl["rope_factor"] is None and not ct.get(
            "lora_enabled", True), ("rl.sampler sglang: rl.min_groups = rl.groups, "
                                    "rl.sglang_prompts_in_flight >= 1, no RoPE scaling, full fine-tuning",
                                    floor, in_flight, rl["rope_factor"])
    groups_per_batch = int(rl.get("sample_groups_per_batch", 1))
    assert groups_per_batch >= 1 and (sampler == "atom" or groups_per_batch == 1), ("rl.sample_groups_per_batch", groups_per_batch)
    # the own sampler's decode forward from a CUDA graph (off by default)
    cuda_graph = bool(rl.get("sampler_cuda_graph", False))
    assert sampler == "atom" or not cuda_graph, "rl.sampler_cuda_graph is the own sampler's"
    # no RoPE scaling: the model's native positions (rl.rope_factor null)
    assert rl["rope_factor"] is not None or cfg["model"].get("rope_scaling") is None, "model.rope_scaling needs rl.rope_factor"
    # SGLang: a group's shared prompt read once per decode step (else each sample reads it);
    # the colocated loop (scripts/rl_persistent.py) has its own memory fraction and read-once
    # switch, its KV room left beside the trainer's resident state; every arm's decode on the
    # fused kernels (atom.engine.fused), colocated or not
    read_once = bool(rl.get("sglang_read_once", True))
    fused = bool(rl.get("sglang_fused", True))
    colocated = {"sglang_mem_fraction_colocated": float(rl.get("sglang_mem_fraction_colocated", 0.80)),
                 "sglang_read_once_colocated": bool(rl.get("sglang_read_once_colocated", read_once))}
    assert 0.0 < colocated["sglang_mem_fraction_colocated"] < 1.0, colocated
    # the samplers' prompt chunk (the exact chunked prefill: the memory and logits do not depend
    # on it), the trainer's chunk unless set
    prefill_chunk = int(rl.get("sampler_prefill_chunk", ct["chunk_size"]))
    assert prefill_chunk > 0 and prefill_chunk % int(cfg["dms"]["window_size"]) == 0, ("rl.sampler_prefill_chunk", prefill_chunk)
    return {**rl, "keep_iterations": keep, "temperature": float(ct.get("policy_gradient_temperature", 1.0)),
            "sampler_prefill_chunk": prefill_chunk,
            "top_p": top_p, "arm": arm, "sample_groups_per_batch": groups_per_batch,
            "sampler_cuda_graph": cuda_graph, "sampler": sampler, "sglang_prompts_in_flight": in_flight,
            "sglang_read_once": read_once, "sglang_fused": fused, **colocated,
            "chat_template_kwargs": dict(rl.get("chat_template_kwargs", {"enable_thinking": True}))}


def pool_prompt(pool: list[dict], index: int, seed: int, block: int) -> dict:
    """The pool prompt at a global index: epochs over the pool, walked in file
    order inside every block of ``block`` rows (a sampling round's window);
    after the first epoch the full blocks
    are reordered per epoch, a partial last block stays last."""
    epoch, offset = divmod(index, len(pool))
    full = len(pool) // block
    at, within = divmod(offset, block)
    if epoch > 0 and at < full:
        at = int(np.random.default_rng(seed + epoch).permutation(full)[at])
    return pool[at * block + within]


def golongrl_reward(sample: dict, record: dict) -> tuple[float, str]:
    """GoLongRL's rule reward of a sample's decoded text (any finish: a capped
    turn scores what it holds), routed by the row's data_source."""
    from atom.third_party.golongrl.rewards import compute_score

    meta = record["meta"]
    value = float(compute_score(record["source"], sample["text"], meta["ground_truth"], meta["extra_info"]))
    return value, "correct" if value == 1 else "partial" if value > 0 else "zero"


def informative_group(rewards: list[float]) -> bool:
    """DAPO's filter_groups (metric score): the float32 rewards' std is above 0."""
    return bool(np.std(np.asarray(rewards, dtype=np.float32)) > 0)


def stream_selection(informative: dict, cursor: int, groups: int, limit: int) -> tuple[int | None, int]:
    """DAPO's selection (the first ``groups`` prompts from ``cursor`` in pool order whose
    rewards differ) as a streamed sampler sees it, ``informative`` the verdict of every
    prompt rewarded so far: (cutoff, bound). No prompt at or past ``bound`` can be
    selected: it is the one after the groups-th informative prompt known (``limit``
    while fewer are known), so it never rises as verdicts arrive. ``cutoff`` is that
    groups-th prompt once every prompt from ``cursor`` up to it is rewarded (the
    selection is then final), else None."""
    known = kept = 0
    for i in sorted(informative):
        if i >= limit:
            break
        known += 1
        kept += informative[i]
        if kept == groups:
            return (i if known == i - cursor + 1 else None), i + 1
    return None, limit


def read_streamed(iter_dir: Path, pattern: str) -> dict:
    """index -> row of the files a streamed stage appends (``pattern`` under ``iter_dir``),
    a last line cut by a killed writer skipped."""
    rows = {}
    for path in sorted(iter_dir.glob(pattern)):
        with open(path, "rb") as f:
            for line in f:
                if line.endswith(b"\n") and line.strip():
                    row = json.loads(line)
                    rows[row["index"]] = row
    return rows


def grpo_advantages(rewards: list[float]) -> list[float]:
    """verl's GRPO outcome advantage of one group: (r - mean) / (std + 1e-6), the
    float32 rewards' unbiased std (norm_adv_by_std_in_grpo)."""
    import torch

    scores = torch.tensor(rewards, dtype=torch.float32)
    return ((scores - scores.mean()) / (scores.std() + 1e-6)).tolist()


def _percentiles(values, ps):
    return {f"p{p}": float(np.percentile(values, p)) for p in ps} if values else None


# =============================================================================
# export
# =============================================================================


CHECKPOINT_PREFIX = "student_model.base_model.model."  # the extend wrapper's PEFT-wrapped student
FULL_CHECKPOINT_PREFIX = "student_model."  # the extend wrapper's student under full fine-tuning
SHARD_BYTES = 4 << 30


def _write_shards(tensors: dict, out: Path) -> dict:
    """bf16 safetensors shards of at most SHARD_BYTES; the index's weight map."""
    import torch
    from safetensors.torch import save_file

    names, shards, size = sorted(tensors), [[]], 0
    for name in names:
        n = tensors[name].numel() * 2
        if shards[-1] and size + n > SHARD_BYTES:
            shards.append([])
            size = 0
        shards[-1].append(name)
        size += n
    weight_map = {}
    for i, group in enumerate(shards):
        file = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({k: tensors[k].to(torch.bfloat16).contiguous() for k in group}, str(out / file), metadata={"format": "pt"})
        weight_map.update({k: file for k in group})
    return weight_map


def _checkpoint_tensors(checkpoint: Path, keep_dms: bool = False) -> tuple[dict, dict]:
    """(base tensors under the base model's names, PEFT adapter tensors) of a
    trainer checkpoint's pytorch_model.bin; eviction parameters dropped unless
    ``keep_dms``."""
    import torch

    return state_tensors(torch.load(checkpoint / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True),
                         keep_dms)


def state_tensors(state: dict, keep_dms: bool = False) -> tuple[dict, dict]:
    """_checkpoint_tensors of the trainer's full state dict (the one its checkpoint holds)."""
    prefix = CHECKPOINT_PREFIX if any(k.startswith(CHECKPOINT_PREFIX) for k in state) else FULL_CHECKPOINT_PREFIX
    base, adapter = {}, {}
    for key, value in state.items():
        assert key.startswith(prefix), f"unexpected checkpoint key {key}"
        name = key[len(prefix):]
        if "dms_" in name and not keep_dms:
            continue
        if ".lora_A.default." in name or ".lora_B.default." in name:
            adapter["base_model.model." + name.replace(".default.", ".")] = value.float().contiguous()
        else:
            base[name.replace(".base_layer.", ".")] = value
    return base, adapter


def export_main(args, cfg: dict, rl: dict) -> None:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    out = Path(args.out)
    if out.exists():
        print(f"EXPORT EXISTS {out}")
        return
    mw = rl["arm"] == "mw"
    if args.checkpoint:
        base, adapter = _checkpoint_tensors(Path(args.checkpoint), keep_dms=mw)
        src = args.checkpoint
    else:
        base, adapter = {}, {}
        model_dir = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(args.model))
        for shard in sorted(model_dir.glob("*.safetensors")):
            base.update({k: v for k, v in load_file(str(shard)).items() if mw or "dms_" not in k})
        src = args.model
    write_export(out, cfg, rl, base, adapter, src)


def write_export(out: Path, cfg: dict, rl: dict, base: dict, adapter: dict, src: str) -> None:
    """The export directory (module docstring) of the policy's tensors, written whole or not
    at all."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    mw = rl["arm"] == "mw"
    if mw:
        # the start student: its config, its key set (the eviction policy included)
        reference = Path(cfg["model"]["name"])
        base_keys = set()
        for shard in sorted(reference.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt") as f:
                base_keys.update(f.keys())
        files = [f for f in reference.iterdir() if f.is_file() and f.suffix != ".safetensors"]
    else:
        reference = Path(rl["base_model"])
        if not reference.is_dir():
            reference = Path(snapshot_download(rl["base_model"], allow_patterns=["*.json", "*.txt", "*.jinja"]))
        index = reference / "model.safetensors.index.json"
        if index.exists():
            base_keys = set(json.loads(index.read_text())["weight_map"])
        else:  # a single-file model
            with safe_open(str(reference / "model.safetensors"), framework="pt") as f:
                base_keys = set(f.keys())
        files = [f for f in reference.iterdir() if f.suffix in (".json", ".txt", ".jinja")]
    tmp = out.with_name(f".{out.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "base").mkdir(parents=True)
    base = dict(base)
    if "lm_head.weight" in base and "lm_head.weight" not in base_keys:
        # tied input and output embeddings: the model's files hold the embedding once
        assert json.loads((reference / "config.json").read_text()).get("tie_word_embeddings"), "an untied lm_head missing"
        del base["lm_head.weight"]
    missing, extra = base_keys - set(base), set(base) - base_keys
    assert not missing and not extra, f"export key set differs from {reference}: missing {sorted(missing)[:5]} extra {sorted(extra)[:5]}"
    weight_map = _write_shards(base, tmp / "base")
    (tmp / "base" / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for f in files:
        if f.name != "model.safetensors.index.json":
            shutil.copy(f, tmp / "base" / f.name)
    if mw and rl["sampler"] == "sglang":
        # SGLang reads the policy from the config alone: the start's, the training config's
        # dms block over it (as the trainer builds its student)
        config = json.loads((tmp / "base" / "config.json").read_text())
        (tmp / "base" / "config.json").write_text(json.dumps({**config, **trainer_dms_kwargs(cfg)}, indent=1))
    if adapter:
        ct = cfg["chunked_training"]
        modules = list(ct.get("lora_target_modules") or ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
        layers = json.loads((reference / "config.json").read_text())["num_hidden_layers"]
        assert len(adapter) == 2 * layers * len(modules), (len(adapter), layers, modules)
        assert all(v.shape[0] == ct["lora_rank"] for k, v in adapter.items() if ".lora_A." in k)
        (tmp / "adapter").mkdir()
        save_file(adapter, str(tmp / "adapter" / "adapter_model.safetensors"), metadata={"format": "pt"})
        (tmp / "adapter" / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": ct["lora_rank"], "lora_alpha": ct["lora_alpha"],
            "lora_dropout": 0.0, "target_modules": modules, "bias": "none", "use_rslora": False,
            "fan_in_fan_out": False, "modules_to_save": None, "base_model_name_or_path": str(out / "base")}, indent=1))
    tmp.rename(out)
    print(f"EXPORT DONE {src} -> {out}: {len(weight_map)} base tensors, {len(adapter)} adapter tensors")


# =============================================================================
# sample
# =============================================================================


def sample_main(args, cfg: dict, rl: dict) -> None:
    import time

    if rl["sampler"] == "sglang":
        import rl_sglang

        return rl_sglang.sample_main(args, cfg, rl)
    from transformers import AutoTokenizer

    began = time.time()
    check_pool_meta(rl)
    pool = LazyJsonl(rl["pool"])
    iter_dir = Path(args.iter_dir)
    iter_dir.mkdir(parents=True, exist_ok=True)
    first = args.cursor + args.round * rl["prompts_per_round"]
    # the processes share the round's prompts and claim batches of them (_sample_mw)
    indices = list(range(first, first + rl["prompts_per_round"]))
    out = iter_dir / f"samples-r{args.round}-s{args.shard}.jsonl"
    done = _round_done(iter_dir, args.round)
    todo = [i for i in indices if i not in done]
    print(f"SAMPLE iteration dir {iter_dir} round {args.round} shard {args.shard}/{args.num_shards}: "
          f"{len(indices)} prompts, {len(done)} done, model {args.model} "
          f"({'base + adapter' if (Path(args.model) / 'adapter').is_dir() else 'base'}), {rl['arm']} arm, "
          f"{rl['sampler']} sampler", flush=True)
    if not todo:
        print("SAMPLE DONE (nothing to do)")
        return
    base_dir = Path(args.model) / "base"
    # the trainer's tokenizer (model.tokenizer_name; the mw export holds the start student's files only)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer_name") or base_dir)
    prompts = []
    # the batches form from the whole round, the same list in every process
    for i in indices:
        p = pool_prompt(pool, i, rl["seed"], rl["prompts_per_round"])
        text = tokenizer.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                             **rl["chat_template_kwargs"])
        ids = tokenizer.encode(text, add_special_tokens=False)
        prompts.append((i, p, ids))
    too_long = [i for i, _, ids in prompts if len(ids) + rl["max_tokens"] > rl["max_model_len"]]
    assert not too_long, f"pool prompts {too_long} leave less than max_tokens {rl['max_tokens']} (pool stage filter drifted)"
    eos = set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    _sample_mw(args, cfg, rl, prompts, tokenizer, eos, out)
    # the process's wall time in this round (build's per-round statistics)
    (iter_dir / f"time-r{args.round}-s{args.shard}.json").write_text(
        json.dumps({"seconds": time.time() - began, "prompts": len(todo)}))


def _sample_record(i: int, p: dict, ids: list, samples: list) -> str:
    return json.dumps({"index": i, "id": p["id"], "source": p["source"], "meta": p["meta"], "prompt_ids": ids,
                       "samples": samples}) + "\n"


def trainer_dms_kwargs(cfg: dict) -> dict:
    """The config's dms block as models.qwen3.train hands it to the student's config."""
    return {k if k.startswith("dms_") else f"dms_{k}": v for k, v in cfg["dms"].items()
            if k not in ("initial_cr", "final_cr", "final_step")}


def _mw_policy(args, cfg: dict, rl: dict):
    """The mw policy as the trainer computes it: the exported eviction model
    (bf16, the training config's RoPE recipe and dms block over the start's
    config, as models.qwen3.train builds it) with the LoRA adapter as a
    separate path in the model's dtype. The dense arm: the same model with
    eviction off (its cache stores a prompt once for the prompt's samples)."""
    import torch

    from atom.sampling import model_class_for
    from atom.rope import rope_scaling_overrides

    base_dir, adapter_dir = Path(args.model) / "base", Path(args.model) / "adapter"
    cls = model_class_for(str(base_dir))
    rope = cfg["model"].get("rope_scaling")
    assert (rope is None and rl["rope_factor"] is None) or float(rope.get("factor", 0)) == float(rl["rope_factor"]), (
        rope, rl["rope_factor"])
    overrides = {} if rope is None else rope_scaling_overrides(cls.config_class.from_pretrained(base_dir), rope)
    dms_kwargs = trainer_dms_kwargs(cfg)
    if cfg["dms"].get("multi_window_gate_only"):
        # the one-shot arm's gate is key-only: the single-window model is the
        # gate-only policy, and its cache shares a prompt's decided memory
        dms_kwargs = {k: v for k, v in dms_kwargs.items() if not k.startswith("dms_multi_window")}
        dms_kwargs["dms_multi_window_enabled"] = False
    if rl.get("arm") == "dense":
        dms_kwargs["dms_disable_eviction"] = True
    model = cls.from_pretrained(base_dir, dtype=getattr(torch, args.dtype), **overrides, **dms_kwargs)
    assert model.config.max_position_embeddings >= rl["max_model_len"], (model.config.max_position_embeddings, rl["max_model_len"])
    if adapter_dir.is_dir():
        from peft import PeftModel

        # the adapter in the model's dtype (the trainer's bf16 compute), not upcast to fp32
        model = PeftModel.from_pretrained(model, str(adapter_dir), autocast_adapter_dtype=False)
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def _mw_generate(model, groups: list, rl: dict, eos: set, pad_id: int, prefill_chunk: int) -> list:
    """One batch: every group's prompt once (left padded), the chunked
    prefill into one multi-window cache, its rows repeated n times (a
    group's n samples share their prompt's memory), then decode at the
    policy-gradient temperature with rl.top_p, each group drawing from its
    own generator over its live rows. Every _DROP_EVERY steps the rows that
    have emitted EOS leave the batch and the cache, so a finished row costs
    neither memory nor decode steps. rl.sampler_cuda_graph replays the decode
    forward from a CUDA graph. Returns per group the n samples (the sampled
    tokens up to the first EOS, their log-probabilities: the full softmax at
    the temperature, which rl_settings makes the policy's own), the prefill's
    seconds, the compression ratio of the rows' memory when each left the
    batch, and its memory (GiB, CUDA only): allocated at entry, the peak of
    prefill + repeat and of decode, and the page pool after the repeat and at
    the end with the share of it in use."""
    import time

    import torch

    from atom.attention_prefill import prefill_in_chunks
    from atom.sampling import Sampling, sample_next

    device = next(model.parameters()).device
    n = rl["samples_per_prompt"]
    rows = [ids for _seed, ids in groups]
    width = max(len(ids) for ids in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for r, ids in enumerate(rows):
        input_ids[r, width - len(ids):] = torch.tensor(ids)
        attention_mask[r, width - len(ids):] = True
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    sampling = Sampling(None, temperature=rl["temperature"], top_p=rl["top_p"], top_k=0)
    generators = [torch.Generator(device=device).manual_seed(seed) for seed, _ids in groups]
    eos_ids = torch.tensor(sorted(eos), device=device)
    # the default preallocation floor: the decode step's per-slot kernels then
    # track the compressed length, not the horizon
    cache = model.get_cache(max_context_length=rl["max_model_len"])
    cuda = torch.cuda.is_available()
    memory = {}
    if cuda:
        memory["entry"] = torch.cuda.memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        began = time.time()
        logits = prefill_in_chunks(model, input_ids, attention_mask, cache, prefill_chunk, position_ids=position_ids).logits[:, -1]
        for layer in cache.layers:
            layer.repeat_rows(n)
        logits = logits.repeat_interleave(n, dim=0)
        if logits.is_cuda:
            torch.cuda.synchronize()
        prefill_seconds = time.time() - began
        if cuda:
            memory["prefill_peak"] = torch.cuda.max_memory_allocated() / 2**30
            memory["pool_repeat"], memory["used_repeat"] = _pool_gib(cache)
            torch.cuda.reset_peak_memory_stats()
        positions = attention_mask.sum(-1, keepdim=True).repeat_interleave(n, dim=0)
        live = list(range(len(rows) * n))  # the original row of every live row
        index = torch.tensor(live, device=device)
        out_tokens = torch.full((len(live), rl["max_tokens"]), -1, dtype=torch.long, device=device)
        out_logps = torch.zeros((len(live), rl["max_tokens"]), dtype=torch.float32, device=device)
        finished = torch.zeros(len(live), dtype=torch.bool, device=device)
        kept = [0.0, 0]  # the leaving page rows' summed kept fraction and their count
        graph = _SamplerGraph(cache, width + rl["max_tokens"]) if rl.get("sampler_cuda_graph") and _capturable(logits) else None
        for step in range(rl["max_tokens"]):
            logp = torch.log_softmax(logits.float() / rl["temperature"], dim=-1)
            token = torch.cat([sample_next(logits[a:b], sampling, generators[g]) for g, a, b in _group_spans(live, n)])
            out_tokens[index, step] = token[:, 0]
            out_logps[index, step] = logp.gather(1, token)[:, 0]
            finished = finished | torch.isin(token[:, 0], eos_ids)
            if step + 1 == rl["max_tokens"]:
                break
            if step % _DROP_EVERY == _DROP_EVERY - 1:
                keep = (~finished).nonzero()[:, 0]
                if keep.numel() < len(live):
                    _add_kept_fraction(cache, finished, kept, positions)
                    if keep.numel() == 0:
                        live = []
                        break
                    if graph is not None:
                        graph.release()
                    for layer in cache.layers:
                        layer.select_rows(keep)
                    live = [live[i] for i in keep.tolist()]
                    index, token, positions, finished = index[keep], token[keep], positions[keep], finished[keep]
                    if graph is not None:
                        graph.refreeze()
            if graph is not None:
                logits, positions = graph.step(model, token, positions)
            else:
                logits = model(input_ids=token, position_ids=positions, past_key_values=cache, use_cache=True).logits[:, -1]
                positions = positions + 1
        if graph is not None:
            graph.release()
        steps = step + 1
    if cuda:
        memory["decode_peak"] = torch.cuda.max_memory_allocated() / 2**30
        memory["pool_end"], memory["used_end"] = _pool_gib(cache)
    if live:
        _add_kept_fraction(cache, torch.ones(len(live), dtype=torch.bool, device=device), kept, positions)
    tokens, logps = out_tokens[:, :steps].tolist(), out_logps[:, :steps].tolist()
    out = []
    for g in range(len(groups)):
        samples = []
        for r in range(g * n, (g + 1) * n):
            stop = next((t for t, token in enumerate(tokens[r]) if token in eos), None)
            end = len(tokens[r]) if stop is None else stop + 1
            samples.append({"completion_ids": tokens[r][:end], "logprobs": logps[r][:end],
                            "finish_reason": "length" if stop is None else "stop"})
        out.append(samples)
    return out, prefill_seconds, kept[1] / max(kept[0], 1e-9), memory


# finished rows leave the batch at this cadence (a host sync)
_DROP_EVERY = 32
# a failed capture can leave the allocator unusable for further captures
_graph_capture_failed = False
# graph decode provisions each single-window row this many steps ahead (its
# memory: steps x rows x one token's K and V over all layers); every window
# costs a re-freeze, a few eager steps and a re-capture
_GRAPH_REPLAY_WINDOW = 1024


def _capturable(tensor) -> bool:
    """Decode on this tensor's device can be replayed from a CUDA graph."""
    return tensor.is_cuda


def _group_spans(live: list, n: int) -> list:
    """(group, first, end) of every group's live rows: rows keep their
    original order, so a group's rows stay contiguous."""
    spans = []
    for i, r in enumerate(live):
        if spans and spans[-1][0] == r // n:
            spans[-1][2] = i + 1
        else:
            spans.append([r // n, i, i + 1])
    return spans


def _add_kept_fraction(cache, leaving, kept: list, processed) -> None:
    """Add the leaving rows' kept memory over their processed tokens, per
    layer and page row as AtomCache.get_cr counts it, to the running sum.
    ``processed`` [rows, 1]: each row's tokens so far, for layers that do not
    count them per row (the single-window cache counts the padded width)."""
    for layer in cache.layers:
        sizes = layer.paged_cache.cache_seq_lengths
        if sizes is None:
            continue
        done = getattr(layer, "true_lengths", None)
        if done is None:
            done = processed.expand(-1, sizes.numel() // processed.numel()).reshape(-1)
        frac = sizes.float() / done.float().clamp(min=1)
        frac = frac.view(leaving.numel(), -1)[leaving]
        kept[0] += float(frac.sum())
        kept[1] += frac.numel()


class _SamplerGraph:
    """CUDA-graph replay of the sampler's decode forward: the cache is frozen
    for the horizon, eager steps precede each capture, replays are credited to the layers'
    host counters, and the freeze is renewed when its replay budget runs out
    or rows leave the batch (release, select_rows, refreeze). A failed capture
    leaves the rest of the process on eager decode."""

    def __init__(self, cache, horizon: int):
        from atom.sampling import GRAPH_WARM_STEPS

        assert all(hasattr(layer, "freeze_for_graph_decode") for layer in cache.layers), "cache layers cannot freeze"
        assert not any(hasattr(layer, "graph_eager_step") for layer in cache.layers), "a layer needs eager steps"
        self.cache, self.horizon = cache, horizon
        self.graph = self.tokens = self.positions = self.cache_position = self.logits = None
        self.replays, self.budget, self.calls, self.capture_at = 0, None, 0, GRAPH_WARM_STEPS + 1
        if not _graph_capture_failed:
            self._freeze()

    def _freeze(self):
        from atom.cache import AtomCombinedCacheLayer

        for layer in self.cache.layers:
            if isinstance(layer, AtomCombinedCacheLayer):
                # provisioned _GRAPH_REPLAY_WINDOW steps ahead, re-frozen on the budget
                # (the multi-window cache bounds its own watermark)
                layer.freeze_for_graph_decode(self.horizon, max_steps=_GRAPH_REPLAY_WINDOW)
            else:
                layer.freeze_for_graph_decode(self.horizon)

    def _credit(self):
        if self.replays:
            for layer in self.cache.layers:
                layer.graph_replay_advance(self.replays)
        self.replays, self.graph, self.budget, self.logits = 0, None, None, None

    def release(self):
        """Credit the replays and return the layers to eager maintenance."""
        self._credit()
        for layer in self.cache.layers:
            layer.unfreeze_for_eager_decode()

    def refreeze(self):
        from atom.sampling import REFREEZE_WARM_STEPS

        if _graph_capture_failed:
            return
        self._freeze()
        self.capture_at = self.calls + REFREEZE_WARM_STEPS + 1

    def step(self, model, token, positions):
        """One decode forward, eager or replayed: the logits and the next positions."""
        import torch

        from atom.sampling import effective_replay_budget

        global _graph_capture_failed
        self.calls += 1
        if self.graph is None and not _graph_capture_failed and self.calls == self.capture_at:
            self.tokens, self.positions = token.clone(), positions.clone()
            self.cache_position = torch.arange(1, device=token.device) + int(positions.max())
            # capture runs the python bookkeeping without the tensor effects
            counters = [layer.graph_host_state() for layer in self.cache.layers]
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.logits = model(input_ids=self.tokens, position_ids=self.positions, cache_position=self.cache_position,
                                        past_key_values=self.cache, use_cache=True).logits
                self.graph = graph
                self.budget = effective_replay_budget(layer.graph_replay_budget() for layer in self.cache.layers)
            except Exception as err:  # never a silent fallback
                _graph_capture_failed = True
                print(f"SAMPLE cuda graph: eager fallback ({str(err)[:200]})", flush=True)
            for layer, state in zip(self.cache.layers, counters):
                layer.restore_graph_host_state(state)
            if self.graph is None:
                for layer in self.cache.layers:
                    layer.unfreeze_for_eager_decode()
        if self.graph is None:
            logits = model(input_ids=token, position_ids=positions, past_key_values=self.cache, use_cache=True).logits[:, -1]
            return logits, positions + 1
        self.tokens.copy_(token)
        self.graph.replay()
        self.replays += 1
        logits = self.logits[:, -1]
        self.positions += 1
        self.cache_position += 1
        positions = self.positions.clone()
        if self.budget is not None and self.replays >= self.budget:
            # the replays' logits stay valid until the next forward
            logits = logits.clone()
            self._credit()
            self.refreeze()
        return logits, positions


def _pool_gib(cache) -> tuple[float, float]:
    """The key and value page pools of every layer (GiB) and the share of
    their pages in use (a page shared by several rows counts once)."""
    pages = used = 0
    gib = 0.0
    for layer in cache.layers:
        paged = layer.paged_cache
        if paged.key_blocks is not None:
            pages += paged.key_blocks.size(0)
            used += int(paged.block_table[paged.block_table != -1].unique().numel())
            gib += 2 * paged.key_blocks.numel() * paged.key_blocks.element_size() / 2**30
    return gib, used / max(pages, 1)


def _sample_mw(args, cfg: dict, rl: dict, prompts: list, tokenizer, eos: set, out: Path) -> None:
    """The mw arm's rollouts from its own memory: the round's prompts in
    batches of rl.sample_groups_per_batch (longest first, the same list in
    every process), each process claiming the next free batch, each prompt's
    draws seeded by its pool index whatever batch it falls in."""
    import time

    import torch

    model = _mw_policy(args, cfg, rl)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prefill_chunk = rl["sampler_prefill_chunk"]
    order = sorted(prompts, key=lambda item: (-len(item[2]), item[0]))
    per_batch = rl["sample_groups_per_batch"]
    batches = [order[start:start + per_batch] for start in range(0, len(order), per_batch)]
    iter_dir = Path(args.iter_dir)
    sampled = 0
    stats = Counter()
    if torch.cuda.is_available():
        # the compiled decode step: a one-row call after a full-size one marks the
        # batch dimension dynamic (a static-batch graph decodes several times slower)
        short = order[0][2][: 2 * int(model.config.dms_window_size)]
        for groups, n in ((min(per_batch, len(order)), rl["samples_per_prompt"]), (1, 1)):
            _mw_generate(model, [(0, short)] * groups, {**rl, "max_tokens": 4, "samples_per_prompt": n, "sampler_cuda_graph": False},
                         eos, pad_id, prefill_chunk)
    with open(out, "a") as f:
        for k, batch in enumerate(batches):
            # a claim is an exclusive file; the loop clears a round's claims before
            # starting its processes, so a batch a dead process held is taken again
            try:
                os.close(os.open(iter_dir / f"claim-r{args.round}-b{k:04d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            done = _round_done(iter_dir, args.round)
            batch = [item for item in batch if item[0] not in done]
            if not batch:
                continue
            sampled += len(batch)
            began = time.time()
            drawn, prefill_seconds, cr, memory = _mw_generate(
                model, [(rl["seed"] * 1_000_003 + i, ids) for i, _p, ids in batch], rl, eos, pad_id, prefill_chunk
            )
            generated = 0
            for (i, p, ids), samples in zip(batch, drawn):
                for smp in samples:
                    smp["text"] = tokenizer.decode(smp["completion_ids"], skip_special_tokens=True)
                    stats[smp["finish_reason"]] += 1
                    generated += len(smp["completion_ids"])
                f.write(_sample_record(i, p, ids, samples))
            f.flush()
            stats["tokens"] += generated
            seconds = time.time() - began
            print(f"SAMPLE batch {k}: {len(batch)} prompts x {rl['samples_per_prompt']}, longest prompt "
                  f"{len(batch[0][2])}, {generated} tokens in {seconds:.0f} s ({generated / max(seconds, 1e-9):.0f} tok/s, "
                  f"prefill {prefill_seconds:.0f} s), cache CR {cr:.2f}", flush=True)
            if memory:
                print("SAMPLE memory GiB: entry {entry:.1f}, prefill+repeat peak {prefill_peak:.1f}, decode peak {decode_peak:.1f}, "
                      "pool after repeat {pool_repeat:.1f} ({used_repeat:.0%} in use), pool at end {pool_end:.1f} "
                      "({used_end:.0%} in use)".format(**memory), flush=True)
    print(f"SAMPLE DONE round {args.round} shard {args.shard}: prompts={sampled} {dict(stats)}")


# =============================================================================
# reward (rl.sampler sglang)
# =============================================================================


SAMPLED = "SAMPLED"  # the streamed samplers have all exited (written by the loop)
REWARD_POLL = 1.0  # seconds between the rewarder's reads when nothing new landed


def reward_main(args, rl: dict) -> None:
    """GoLongRL's rewards of the streamed prompts as the samplers write them, a line per
    prompt (index, rewards, reasons) in rewards-<launch>.jsonl; ends once the samplers
    are done (iter_dir/SAMPLED) and every prompt written is rewarded. Each prompt is
    rewarded once: its line is the reward the samplers' selection and build use."""
    import time

    iter_dir = Path(args.iter_dir)
    done = set(read_streamed(iter_dir, "rewards-*.jsonl"))
    offsets, count = {}, 0
    with open(iter_dir / f"rewards-{args.launch}.jsonl", "a") as out:
        while True:
            finished = (iter_dir / SAMPLED).exists()  # before the reads: a record written before it is read below
            new = 0
            for path in sorted(iter_dir.glob("samples-r*-s*.jsonl")):
                with open(path, "rb") as f:
                    f.seek(offsets.get(path, 0))
                    for line in f:
                        if not line.endswith(b"\n"):
                            break  # a record still being written
                        offsets[path] = offsets.get(path, 0) + len(line)
                        record = json.loads(line) if line.strip() else None
                        if record is None or record["index"] in done:
                            continue
                        scored = [golongrl_reward(smp, record) for smp in record["samples"]]
                        out.write(json.dumps({"index": record["index"], "rewards": [v for v, _ in scored],
                                              "reasons": [why for _, why in scored]}) + "\n")
                        out.flush()
                        done.add(record["index"])
                        new += 1
            count += new
            if finished and not new:
                break
            if not new:
                time.sleep(REWARD_POLL)
    print(f"REWARD DONE {count} prompts rewarded ({len(done)} in all)")


# =============================================================================
# build
# =============================================================================


def build_main(args, rl: dict) -> int:
    from atom import rollout_targets as rt

    iter_dir = Path(args.iter_dir)
    records, rounds = {}, set()
    per_round = rl["prompts_per_round"]
    rewarded, aborted = None, 0
    if rl["sampler"] == "sglang":
        # streamed: the selection from the rewards the samplers used; every prompt up to the
        # groups-th informative one in pool order is in, the prompts after it may be aborted or
        # never sampled (none can be selected); the rounds are those up to that prompt's
        records = read_streamed(iter_dir, "samples-r*-s*.jsonl")
        rewarded = read_streamed(iter_dir, "rewards-*.jsonl")
        limit = args.cursor + rl["max_rounds"] * per_round
        cutoff, _ = stream_selection({i: informative_group(v["rewards"]) for i, v in rewarded.items()},
                                     args.cursor, rl["groups"], limit)
        last = limit - 1 if cutoff is None else cutoff
        end = args.cursor + ((last - args.cursor) // per_round + 1) * per_round
        missing = [i for i in range(args.cursor, last + 1) if i not in records or i not in rewarded]
        assert not missing, f"streamed prompts missing before the selection's end {last}: {missing[:5]} ({len(missing)})"
        records = {i: r for i, r in records.items() if i < end}
        rounds = set(range((end - args.cursor) // per_round))
        aborted = end - args.cursor - len(records)
    for path in sorted(iter_dir.glob("samples-r*-s*.jsonl")) if rewarded is None else ():
        rounds.add(int(path.name.split("-")[1][1:]))
        for r in _read_jsonl(path):
            records[r["index"]] = r
    assert records, f"no samples under {iter_dir}"
    assert rounds == set(range(len(rounds))), f"rounds {sorted(rounds)} are not 0..R-1"
    expected = set(range(args.cursor, args.cursor + len(rounds) * per_round))
    assert set(records) == expected or (rewarded is not None and set(records) <= expected), (
        f"sampled prompts differ from rounds 0..{len(rounds) - 1} after cursor {args.cursor}: "
        f"missing {sorted(expected - set(records))[:5]} extra {sorted(set(records) - expected)[:5]}")
    n = rl["samples_per_prompt"]
    stats = {"sampled_prompts": len(records), "reasons": Counter(), "by_source": {}, "finish": Counter()}
    informative, rewards_of, completion_tokens = {}, {}, []
    for index in sorted(records):
        r = records[index]
        assert len(r["samples"]) == n, (index, len(r["samples"]))
        rewards = []
        for j, smp in enumerate(r["samples"]):
            if rewarded is not None:
                value, reason = rewarded[index]["rewards"][j], rewarded[index]["reasons"][j]
            else:
                value, reason = golongrl_reward(smp, r)
            rewards.append(value)
            stats["reasons"][reason] += 1
            stats["finish"][smp["finish_reason"]] += 1
            completion_tokens.append(len(smp["completion_ids"]))
        r["rewards"] = rewards
        src = stats["by_source"].setdefault(r["source"], {"prompts": 0, "reward_sum": 0.0, "informative": 0})
        src["prompts"] += 1
        src["reward_sum"] += sum(rewards)
        rewards_of.setdefault(r["source"], []).extend(rewards)
        if informative_group(rewards):
            src["informative"] += 1
            informative.setdefault(r["source"], []).append((r, rewards))
    stats["rounds_detail"] = round_stats(iter_dir, records, rl, informative)
    # every source's groups whose rewards differ, in pool order; the first rl.groups train
    informative = sorted((g for v in informative.values() for g in v), key=lambda g: g[0]["index"])
    groups = informative[: rl["groups"]]
    # the floor: below rl.min_groups informative groups another round is sampled (up
    # to max_rounds); at or above it the step takes the groups there are
    floor = int(rl.get("min_groups", rl["groups"]))
    if len(informative) < floor and len(rounds) < rl["max_rounds"]:
        print(f"SHORTFALL informative groups {len(informative)} < floor {floor} after {len(rounds)} rounds ({len(records)} prompts)")
        return SHORTFALL
    # whole micro-batches on every rank: the kept groups a multiple of --multiple (the
    # GPUs), the last groups in pool order dropped
    multiple = max(int(getattr(args, "multiple", 1) or 1), 1)
    if len(groups) % multiple:
        dropped = len(groups) % multiple
        print(f"MULTIPLE {len(groups)} groups -> {len(groups) - dropped} (a multiple of {multiple}): the last {dropped} dropped")
        groups = groups[: len(groups) - dropped]
    for src, v in stats["by_source"].items():
        v.update(reward_mean=v["reward_sum"] / (n * v["prompts"]), std=float(np.std(rewards_of[src])),
                 selected=sum(g[0]["source"] == src for g in groups))
    stats.update(informative=len(informative), rounds=len(rounds), cursor_next=args.cursor + len(rounds) * per_round,
                 aborted=aborted,
                 reward_mean=sum(v["reward_sum"] for v in stats["by_source"].values()) / (n * len(records)),
                 capped_frac=stats["finish"]["length"] / max(sum(stats["finish"].values()), 1),
                 completion_tokens_mean=float(np.mean(completion_tokens)))
    if len(groups) < floor or not groups:
        print(f"SHORTFALL informative groups {len(groups)} < floor {floor} after {len(rounds)} rounds ({len(records)} prompts)")
        return SHORTFALL
    rows, targets = [], iter_dir / "targets"
    shutil.rmtree(targets, ignore_errors=True)
    for r, rewards in groups:
        advantages = grpo_advantages(rewards)
        for j, (smp, a) in enumerate(zip(r["samples"], advantages)):
            ids = r["prompt_ids"] + smp["completion_ids"]
            assert len(ids) <= rl["max_model_len"], len(ids)
            start = len(r["prompt_ids"])
            rt.write_row(targets, rt.row_key(ids), np.arange(start, len(ids)), np.asarray(smp["logprobs"]), a)
            rows.append({"id": f"{r['id']}#{j}", "source": r["source"], "token_ids": ids, "completion_start": start,
                         "reward": rewards[j], "advantage": a})
    _write_jsonl_atomic(rows, iter_dir / "rows.jsonl")
    stats.update(rows=len(rows))
    stats["reasons"], stats["finish"] = dict(stats["reasons"]), dict(stats["finish"])
    (iter_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"BUILD DONE rows={len(rows)} informative={len(informative)}/{len(records)} reward_mean="
          f"{stats['reward_mean']:.3f} capped={stats['capped_frac']:.3f} tokens={stats['completion_tokens_mean']:.0f} "
          f"cursor_next={stats['cursor_next']}")
    if os.environ.get("WANDB_RUN_ID") and args.wandb_step is not None:
        import wandb

        run = wandb.init(id=os.environ["WANDB_RUN_ID"], resume="allow")
        run.log({"rl/reward_mean": stats["reward_mean"], "rl/informative_frac": len(informative) / len(records),
                 "rl/capped_frac": stats["capped_frac"], "rl/completion_tokens": stats["completion_tokens_mean"],
                 **{f"rl/reward_{k}": v["reward_sum"] / (n * v["prompts"]) for k, v in stats["by_source"].items()},
                 "train/global_step": args.wandb_step})
        run.finish()
    return 0


def round_stats(iter_dir: Path, records: dict, rl: dict, informative: dict) -> list[dict]:
    """Per sampling round: prompts, the groups the filter keeps and their
    share, completion lengths, the capped share, the mean reward per task, and
    the round's wall time (its slowest process)."""
    from atom.third_party.golongrl.rewards import task_of

    kept = {g[0]["index"] for v in informative.values() for g in v}
    per_round = rl["prompts_per_round"]
    first = min(records)
    out = []
    for rnd in sorted({(i - first) // per_round for i in records}):
        items = [records[i] for i in records if (i - first) // per_round == rnd]
        lengths = [len(smp["completion_ids"]) for r in items for smp in r["samples"]]
        capped = sum(smp["finish_reason"] == "length" for r in items for smp in r["samples"])
        by_task = {}
        for r in items:
            by_task.setdefault(task_of(r["source"], r["meta"]["extra_info"]), []).extend(r["rewards"])
        times = [json.loads(path.read_text()) for path in iter_dir.glob(f"time-r{rnd}-s*.json")]
        # aborted: the round's prompts with no samples (a streamed sampler's, past the selection)
        row = {"round": rnd, "prompts": len(items), "aborted": per_round - len(items), "kept": sum(r["index"] in kept for r in items),
               "completion_tokens": _percentiles(lengths, (50, 95, 100)), "completion_tokens_mean": float(np.mean(lengths)),
               "capped_frac": capped / max(len(lengths), 1),
               "reward_by_task": {t: float(np.mean(v)) for t, v in sorted(by_task.items())},
               "seconds": max((t["seconds"] for t in times), default=None)}
        row["kept_frac"] = row["kept"] / max(row["prompts"], 1)
        print(f"ROUND {rnd}: prompts {row['prompts']} kept {row['kept']} ({row['kept_frac']:.2f}) completion tokens "
              f"mean {row['completion_tokens_mean']:.0f} {row['completion_tokens']} capped {row['capped_frac']:.3f} "
              f"seconds {row['seconds']} reward {row['reward_by_task']} aborted {row['aborted']}", flush=True)
        out.append(row)
    return out


# =============================================================================
# config
# =============================================================================


def rows_main(args, rl: dict) -> None:
    iter_dir, n = Path(args.iter_dir), rl["samples_per_prompt"]
    records = read_streamed(iter_dir, "samples-r*-s*.jsonl")
    expected = range(args.cursor, args.cursor + rl["max_rounds"] * rl["prompts_per_round"])
    missing = [i for i in expected if i not in records]
    assert not missing, f"prompts not sampled: {missing[:5]} ({len(missing)} of {len(expected)})"
    assert expected[-1] < len(LazyJsonl(rl["pool"])), ("the prompts run past the pool's end", expected[-1])
    rows, prompts, completions, capped = [], [], [], 0
    for i in expected:
        r = records[i]
        assert len(r["samples"]) == n, (i, len(r["samples"]))
        for j, smp in enumerate(r["samples"]):
            ids = r["prompt_ids"] + smp["completion_ids"]
            assert len(ids) <= rl["max_model_len"], len(ids)
            rows.append({"id": f"{r['id']}#{j}", "source": r["source"], "token_ids": ids,
                         "completion_start": len(r["prompt_ids"])})
            prompts.append(len(r["prompt_ids"]))
            completions.append(len(smp["completion_ids"]))
            capped += smp["finish_reason"] == "length"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl_atomic(rows, out)
    print(f"ROWS DONE rows={len(rows)} prompts {expected[0]}..{expected[-1]} prompt tokens p50/p95/max="
          f"{'/'.join(f'{v:.0f}' for v in _percentiles(prompts, (50, 95, 100)).values())} completion tokens mean="
          f"{float(np.mean(completions)):.0f} capped={capped / len(rows):.3f} -> {out}")


def config_main(args, cfg: dict, rl: dict) -> None:
    iter_dir = Path(args.iter_dir)
    rows = sum(1 for _ in open(iter_dir / "rows.jsonl"))
    assert rows == rl["groups"] * rl["samples_per_prompt"], (rows, rl["groups"], rl["samples_per_prompt"])
    hf = cfg["hf_trainer"]
    group = int(cfg.get("chunked_training", {}).get("shared_prompt_groups", 0) or 0)
    per_device = group if group else 1
    assert group in (0, rl["samples_per_prompt"]), ("shared_prompt_groups must be the group size", group, rl["samples_per_prompt"])
    assert hf["per_device_train_batch_size"] == per_device, (per_device, hf["per_device_train_batch_size"])
    # the optimizer steps of the iteration: rows / global_batch at the nominal shape; with
    # fewer rows (rl.min_groups) one step over them all, the accumulation following the rows
    global_batch = min(rl["global_batch"], rows)
    assert rows % global_batch == 0 and global_batch % (args.gpus * per_device) == 0, (
        "rows per iteration must fill whole steps of whole micro-batches on every rank", rows, global_batch, args.gpus, per_device)
    steps = rows // global_batch
    accumulation = global_batch // (args.gpus * per_device)
    out = json.loads(json.dumps(cfg))
    out["data"].update(blend="RolloutRows:1.0", rollout_rows=str(iter_dir / "rows.jsonl"),
                       rollout_targets=str(iter_dir / "targets"), train_samples=rows)
    out["hf_trainer"].update(max_steps=steps * (args.iteration + 1), save_steps=steps,
                             gradient_accumulation_steps=accumulation,
                             resume_from_checkpoint="auto", ignore_data_skip=True)
    if args.output_dir:
        out["hf_trainer"]["output_dir"] = args.output_dir
    if args.iteration > 0:
        # exactly the previous iteration's checkpoint: falling back past an
        # incomplete one would train this iteration's rows for two iterations' steps
        out["hf_trainer"]["resume_from_checkpoint"] = str(
            Path(out["hf_trainer"]["output_dir"]) / f"checkpoint-{steps * args.iteration}")
    if args.wandb:
        out["hf_trainer"]["report_to"] = ["wandb"]
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"CONFIG iteration {args.iteration}: {rows} rows, {steps} steps -> max_steps {steps * (args.iteration + 1)}, "
          f"accum {accumulation} x {per_device} rows on {args.gpus} GPUs -> {args.out}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("export")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="a model directory (safetensors; eviction keys dropped): no adapter")
    source.add_argument("--checkpoint", help="a trainer checkpoint directory (pytorch_model.bin): base + adapter")
    p.add_argument("--out", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--model", required=True)
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--dtype", default="bfloat16", help="the mw sampler's dtype (the trainer's compute dtype)")
    p.add_argument("--launch", default=None, help="rl.sampler sglang: this start's name in the streamed files")
    p = sub.add_parser("reward")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--launch", required=True, help="this start's name in the rewards file")
    p = sub.add_parser("build")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--wandb-step", type=int, default=None)
    p.add_argument("--multiple", type=int, default=1, help="keep a multiple of this many groups (the GPUs: whole micro-batches per rank)")
    p = sub.add_parser("rows")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("config")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--wandb", action="store_true")
    for name, p in sub.choices.items():
        p.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    rl = rl_settings(cfg)
    if args.stage == "export":
        export_main(args, cfg, rl)
    elif args.stage == "sample":
        sample_main(args, cfg, rl)
    elif args.stage == "reward":
        reward_main(args, rl)
    elif args.stage == "build":
        return build_main(args, rl)
    elif args.stage == "rows":
        rows_main(args, rl)
    else:
        config_main(args, cfg, rl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
