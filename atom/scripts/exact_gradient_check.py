#!/usr/bin/env python3
# Copyright 2026 Imperial College London.
# Licensed under the Apache License, Version 2.0.
"""The exact carry gradient on the real model, one GPU: the gradient of one
training step under reverse recompute against the reference it must equal,
the one-chunk full-sequence gradient (dense arm) or the gradient through the
compacted carry kept in the graph (mw arm), and against the detached carry.

    python scripts/exact_gradient_check.py --variants-dir <one length's variant configs> \\
        --names dense-unchunked,dense-plain,dense-exact,mw-exact-e0.01 --mw-reference --out <json>

The variants are training configs of one packed length sharing their data
section: the dense trio shares one student, the mw variant its own start. Every step
runs the trainer's chunk loop (ModifiedTrainer.training_step) on the same
packed row under the trainer's precision (fp32 master weights computed in
bf16 under autocast, as FSDP's mixed precision casts them); the
detached-carry run of the mw variant is its config with the flag off. The
supervision mask is the row's own and, with --end-tokens, its last tokens
only (the long-source shape: the loss after the carried context). LoRA B is
zero (the launch state: the carried gradient reaches B and the norms) and
drawn with --lora-b-std (every adapted projection carries gradient). Per
parameter family: cosine, norm ratio and the largest relative gap against the
reference; per step: loss, wall time, peak memory, the allocated memory at
every backward and the step's logs. One "RESULT gradcheck ..." line per
comparison and one "RESULT gradstep ..." line per step.

    python scripts/exact_gradient_check.py --config <a training config with exact_carry_gradient> \\
        [--checkpoint <trainer checkpoint>] --rows 8 --out <json> [--wandb-step <step>]

The config mode: the detached-carry gradient (the config with the flag off and
prompt-only chunks skipped) against the exact one on the first rows of the
config's data, accumulated as the trainer does; with --checkpoint the
trained weights of that checkpoint (its pytorch_model.bin). The policy-
gradient loop runs it on an iteration's rows and logs the cosine.
"""

import argparse
import dataclasses
import functools
import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))  # the models package (not in the installed atom)

from atom.chunked_training import ChunkedTrainingConfig, compact_carried_state
from atom.training.engine import (
    ChunkedExtendModel,
    DistillationModelArguments,
    DistillMaskCollator,
    AtomTrainerState,
    ModelArguments,
    ModifiedTrainer,
    attach_extend_lora,
    dms_schedule,
    get_student_model,
    get_tokenizer,
)

FAMILIES = ("lora_A", "lora_B", "gate", "scorer", "norm", "other")
STEP_LOGS = (
    "dms_exact_keep_mismatch", "dms_exact_kv_mismatch", "dms_ever_carried_frac", "dms_ever_carried_frac_max",
    "dms_memory_reads_prepass", "dms_boundary_candidate_closed_frac", "dms_simulated_attention_cr",
)


def family(name: str) -> str:
    for key, fam in (("lora_A", "lora_A"), ("lora_B", "lora_B"), ("dms_proj_alpha", "gate"),
                     ("qk_scorer", "scorer"), ("norm", "norm")):
        if key in name:
            return fam
    return "other"


def compare(grads: dict, reference: dict) -> dict:
    """Per family and over all parameters: cosine, norm ratio and the largest
    relative gap (max |a - b| / max |b| over a parameter) of grads against
    reference."""
    assert set(grads) == set(reference), set(grads) ^ set(reference)
    names = sorted(reference)
    out = {}
    for fam in FAMILIES + ("all",):
        selected = [n for n in names if fam == "all" or family(n) == fam]
        if not selected:
            continue
        a = torch.cat([grads[n].flatten().double() for n in selected])
        b = torch.cat([reference[n].flatten().double() for n in selected])
        norm_a, norm_b = a.norm(), b.norm()
        out[fam] = {
            "cos": (a @ b / (norm_a * norm_b)).item() if norm_a > 0 and norm_b > 0 else float("nan"),
            "ratio": (norm_a / norm_b).item() if norm_b > 0 else float("nan"),
            "gap": max(((grads[n] - reference[n]).abs().max()
                        / reference[n].abs().max().clamp(min=1e-12)).item() for n in selected),
            "ref_norm": norm_b.item(),
            "params": len(selected),
        }
    return out


def chunked_config(cfg: dict) -> ChunkedTrainingConfig:
    return ChunkedTrainingConfig(**{k: v for k, v in cfg["chunked_training"].items() if k != "enabled"})


def load_student(cfg: dict, chunked: ChunkedTrainingConfig, device: str):
    """The variant's student as the training entry builds it (the eviction
    kwargs, the merged RoPE scaling, the extend LoRA), and its tokenizer."""
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    model_cfg, dms_cfg = cfg["model"], cfg["dms"]
    dms_kwargs = {f"dms_{k}" if not k.startswith("dms_") else k: v for k, v in dms_cfg.items()
                  if k not in ("initial_cr", "final_cr", "final_step")}
    model_args = DistillationModelArguments(student=ModelArguments(
        model_name_or_path=model_cfg["name"], dtype=model_cfg.get("dtype", "float32"),
        forward_fn_kwargs=model_cfg.get("forward_fn_kwargs", {}), rope_scaling=model_cfg.get("rope_scaling"),
        tokenizer_name_or_path=model_cfg.get("tokenizer_name")))
    student = get_student_model(model_args, model_constructor=Qwen3ForCausalLMAtom,
                                zero_out_proj_alpha=False, dms_kwargs=dms_kwargs)
    student = trainer_precision(attach_extend_lora(student, chunked).to(device), cfg)
    return student, get_tokenizer(model_args.student)


def trainer_precision(student, cfg: dict):
    """The trainer's compute precision on one process: under ``bf16`` FSDP's
    mixed precision casts every parameter and buffer to bf16 for the forward
    (the fp32 masters stay sharded) under autocast, so the student is cast
    the same way. Autocast over fp32 parameters is another model: an fp32
    RMSNorm weight promotes its bf16 input, q and k leave q_norm / k_norm in
    fp32 while v stays bf16, and the attention kernel refuses the mixture."""
    if cfg["hf_trainer"].get("bf16"):
        student.to(torch.bfloat16)
    return student


def schedule_for(cfg: dict, out_dir: str):
    """The variant's compression schedule (the trainer's, on the variant's
    training arguments without the multi-process sharding)."""
    from transformers import TrainingArguments

    trainer_cfg = dict(cfg["hf_trainer"])
    trainer_cfg.update(fsdp="", report_to=[], output_dir=out_dir)
    trainer_cfg.pop("fsdp_config", None)
    dms_cfg = cfg["dms"]
    return functools.partial(dms_schedule, training_args=TrainingArguments(**trainer_cfg),
                             dms_initial_cr=dms_cfg["initial_cr"], dms_final_cr=dms_cfg["final_cr"],
                             dms_final_step=dms_cfg.get("final_step"))


def load_batches(cfg: dict, tokenizer, first: int, count: int) -> list[dict]:
    """``count`` collated rows of the config's dataset from ``first`` (a
    prepared cache, or rollout rows with their targets), without the
    per-source key the trainer alone resolves."""
    import atom.training.data as rf_datasets
    from atom.training.data import ConfiguredTokenizer, configure_assistant_masking
    from models.qwen3.train import _create_train_dataset

    data_cfg = cfg["data"]
    if data_cfg.get("one_per_window"):
        tokenizer.padding_side = "right"  # pads after the sample, as the training entry sets
    rollout_targets = None
    if data_cfg.get("rollout_rows"):
        from atom.rollout_targets import RolloutTargets

        rf_datasets.set_rollout_rows(data_cfg["rollout_rows"])
        rollout_targets = RolloutTargets(data_cfg["rollout_targets"])
    configured = ConfiguredTokenizer(tokenizer=tokenizer, apply_chat_template_kwargs=data_cfg.get("tokenizer_kwargs", {}),
                                     encode_kwargs={})
    # this harness collates one row per micro-step, whatever the trainer's micro-batch
    configure_assistant_masking(data_cfg, configured, {**cfg["hf_trainer"], "per_device_train_batch_size": 1})
    dataset = _create_train_dataset(data_cfg, configured)
    collator = DistillMaskCollator(tokenizer=tokenizer, padding="max_length", max_length=data_cfg["max_length"],
                                   return_tensors="pt", rollout_targets=rollout_targets)
    batches = []
    for row in range(first, first + count):
        batch = collator([dataset[row]])
        batch.pop("dms_source", None)
        batches.append(batch)
    return batches


def end_mask(batch: dict, tokens: int) -> torch.Tensor:
    """Supervision on the row's last ``tokens`` valid positions only."""
    attention = batch["attention_mask"][0].bool()
    valid = int(attention.sum())
    mask = torch.zeros_like(attention)
    mask[max(valid - tokens, 0):valid] = True
    return (mask & attention).unsqueeze(0)


def shared_prompt_group(batch: dict, groups: int, completion_tokens: int) -> dict:
    """``groups`` rows from one row: the prefix before the last
    ``completion_tokens`` tokens shared, the tail rolled by the row index (a
    different completion per row, the same tokens), the tail supervised; the
    batch the shared-prompt group step trains (the completion starts at the
    first supervised position)."""
    ids = batch["input_ids"]
    assert ids.size(0) == 1 and 0 < completion_tokens < ids.size(1), (ids.shape, completion_tokens)
    start = ids.size(1) - completion_tokens
    rows = ids.repeat(groups, 1)
    for r in range(1, groups):
        rows[r, start:] = torch.roll(ids[0, start:], r)
    distill = torch.zeros_like(rows, dtype=torch.bool)
    distill[:, start:] = True
    out = {"input_ids": rows, "attention_mask": torch.ones_like(rows, dtype=torch.bool), "distill_mask": distill,
           "dms_sample_id": torch.arange(groups) + int(batch["dms_sample_id"].reshape(-1)[0]) * groups}
    if "dms_ce_normalizer" in batch:
        out["dms_ce_normalizer"] = batch["dms_ce_normalizer"].reshape(-1)[:1].repeat(groups)
    return out


def with_mask(batch: dict, mask: torch.Tensor | None) -> dict:
    if mask is None:
        return dict(batch)
    out = {k: v for k, v in batch.items() if k != "dms_ce_normalizer"}  # the row's normaliser follows its own mask
    out["distill_mask"] = mask
    return out


def load_checkpoint(student, chunked, schedule, tokenizer, checkpoint: str, forward_kwargs=None) -> None:
    """The trainer checkpoint's weights (its pytorch_model.bin is the extend
    wrapper's state) into the student."""
    wrapper = ChunkedExtendModel(student_model=student, trainer_state=_trainer_state(), dms_schedule=schedule,
                                 tokenizer=tokenizer, chunked_training_config=chunked,
                                 forward_fn_kwargs_student=forward_kwargs)
    state = torch.load(str(Path(checkpoint) / "pytorch_model.bin"), map_location="cpu", mmap=True, weights_only=True)
    wrapper.load_state_dict(state)


def apply_trainer_checkpointing(student, cfg: dict) -> None:
    """Activation checkpointing on the layers the trainer's FSDP config
    checkpoints, so one GPU holds the trainer's activations per chunk."""
    fsdp = cfg["hf_trainer"].get("fsdp_config") or {}
    if not fsdp.get("activation_checkpointing"):
        return
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)

    names = set(fsdp.get("transformer_layer_cls_to_wrap") or [])
    apply_activation_checkpointing(
        student, checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: type(m).__name__ in names)


def set_lora_b(student, std: float, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in student.named_parameters():
            if "lora_B" in name:
                if std == 0.0:
                    parameter.zero_()
                else:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator).mul_(std).to(parameter.dtype))


def _allocated_gib() -> float:
    return torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


class _Accelerator:
    """The trainer's accelerator surface the chunk loop uses; records the
    allocated memory around every backward."""

    distributed_type = SimpleNamespace(name="NO")

    def __init__(self):
        self.allocated = []

    @contextmanager
    def no_sync(self, _model):
        yield

    def backward(self, loss, **_kwargs):
        before = _allocated_gib()
        loss.backward()
        self.allocated.append((before, _allocated_gib()))


def _autocast(device: torch.device, enabled: bool):
    return (lambda: torch.autocast(device.type, dtype=torch.bfloat16)) if enabled else nullcontext


def _trainer_state() -> AtomTrainerState:
    state = AtomTrainerState()
    state.trainer = SimpleNamespace(state=SimpleNamespace(global_step=0), args=SimpleNamespace(
        process_index=0, logging_strategy=SimpleNamespace(value="steps"), logging_steps=1, max_steps=1))
    return state


def _grads(student) -> dict:
    return {n: p.grad.detach().float().clone() for n, p in student.named_parameters() if p.grad is not None}


@dataclasses.dataclass
class StepResult:
    grads: dict
    loss: float
    logs: dict
    wall: float
    peak: float
    backward: list

    def row(self) -> dict:
        return {"loss": self.loss, "wall_s": self.wall, "peak_gib": self.peak, "backward_gib": self.backward,
                "logs": self.logs}


def run_step(student, chunked, schedule, tokenizer, batches, accumulation, autocast, forward_kwargs=None) -> StepResult:
    """One ModifiedTrainer.training_step per batch under ``chunked``, the
    gradients accumulated over the batches as the trainer's micro-steps."""
    student.zero_grad(set_to_none=True)
    device = next(student.parameters()).device
    state = _trainer_state()
    wrapper = ChunkedExtendModel(student_model=student, trainer_state=state, dms_schedule=schedule,
                                 tokenizer=tokenizer, chunked_training_config=chunked,
                                 forward_fn_kwargs_student=forward_kwargs)
    accelerator = _Accelerator()
    fake = SimpleNamespace(
        chunked_training_config=chunked, optimizer=SimpleNamespace(), source_names=None,
        _prepare_inputs=lambda inputs: {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()},
        args=SimpleNamespace(optim="adamw_torch", n_gpu=1, torch_empty_cache_steps=None),
        accelerator=accelerator, compute_loss_context_manager=_autocast(device, autocast),
        current_gradient_accumulation_steps=accumulation, trainer_state=state, state=SimpleNamespace(global_step=0),
    )
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    losses = [float(ModifiedTrainer.training_step(fake, wrapper, dict(batch))) for batch in batches]
    if cuda:
        torch.cuda.synchronize()
    logs = {k: float(v) for k, v in state.logs.items()
            if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1)}
    return StepResult(grads=_grads(student), loss=sum(losses) / len(losses), logs=logs, wall=time.time() - start,
                      peak=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0, backward=accelerator.allocated)


def hinge_active(logs: dict, schedule) -> float:
    """The trainer's row gate of the memory-reads hinge from the exact step's
    logged pre-pass reads (one row): 1 where the reads exceed the target."""
    target_frac, _target_cr = schedule(0)
    return 1.0 if logs["dms_memory_reads_prepass"] > 1.0 - target_frac else 0.0


def in_graph_grads(student, chunked, schedule, tokenizer, batch, accumulation, autocast, active,
                   forward_kwargs=None) -> dict:
    """The mw reference: the chunks in order, each carry compacted from its
    candidates with their graph (keys and values included), one backward."""
    student.zero_grad(set_to_none=True)
    device = next(student.parameters()).device
    config = dataclasses.replace(chunked, exact_carry_gradient=False)
    wrapper = ChunkedExtendModel(student_model=student, trainer_state=_trainer_state(), dms_schedule=schedule,
                                 tokenizer=tokenizer, chunked_training_config=config,
                                 forward_fn_kwargs_student=forward_kwargs)
    wrapper.train()
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    ids, attention = inputs["input_ids"], inputs["attention_mask"]
    gate = None if active is None else torch.full((ids.size(0),), float(active), device=device)
    context = _autocast(device, autocast)
    total = carried = None
    for start in range(0, ids.size(1), chunked.chunk_size):
        end = start + chunked.chunk_size
        with context():
            output = wrapper(
                input_ids=ids[:, start:end], attention_mask=attention[:, start:end], sequence_input_ids=ids,
                sequence_attention_mask=attention, chunk_start=start, carried_states=carried,
                distill_mask=inputs.get("distill_mask"), dms_sample_id=inputs.get("dms_sample_id"),
                ce_normalizer=inputs.get("dms_ce_normalizer"), memory_reads_hinge_active=gate, exact_pass="graph",
            )
        total = output.loss if total is None else total + output.loss
        carried = None if output.candidates is None else [
            compact_carried_state(candidate, int(candidate.keep.sum(dim=2).max())) for candidate in output.candidates
        ]
    (total / accumulation).backward()
    return _grads(student)


def result_line(kind: str, **fields) -> str:
    cells = []
    for key, value in fields.items():
        if isinstance(value, float):
            cells.append(f"{key}={value:.6g}")
        elif isinstance(value, (list, tuple)):
            cells.append(f"{key}={json.dumps(value, separators=(',', ':'))}")
        else:
            cells.append(f"{key}={value}")
    return f"RESULT {kind} " + " ".join(cells)


def report_step(ctx: int, variant: str, lora_b: float, mask: str, step: StepResult) -> None:
    print(result_line("gradstep", ctx=ctx, variant=variant, lora_b=lora_b, mask=mask, loss=step.loss,
                      wall_s=round(step.wall, 1), peak_gib=round(step.peak, 2),
                      backward_gib=[round(after, 2) for _before, after in step.backward],
                      **{k: step.logs[k] for k in STEP_LOGS if k in step.logs}), flush=True)


def report_pair(ctx: int, arm: str, pair: str, lora_b: float, mask: str, grads: dict, reference: dict,
                loss: float, loss_ref: float) -> dict:
    stats = compare(grads, reference)
    whole = stats["all"]
    print(result_line("gradcheck", ctx=ctx, arm=arm, pair=pair, lora_b=lora_b, mask=mask, cos=whole["cos"],
                      ratio=whole["ratio"], gap=whole["gap"], loss=loss, loss_ref=loss_ref,
                      **{f"cos_{fam}": stats[fam]["cos"] for fam in FAMILIES if fam in stats},
                      **{f"ratio_{fam}": stats[fam]["ratio"] for fam in FAMILIES if fam in stats}), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants-dir", help="one length's variant configs (variants --fit L)")
    parser.add_argument("--config", help="a training config with exact_carry_gradient: the detached carry against it")
    parser.add_argument("--checkpoint", help="config mode: the trainer checkpoint whose weights to load")
    parser.add_argument("--rows", type=int, default=8, help="config mode: rows (accumulated) from --row")
    parser.add_argument("--wandb-step", type=int, default=None, help="config mode: log the cosine at this step")
    parser.add_argument("--names", default="dense-unchunked,dense-plain,dense-exact",
                        help="comma-separated variants: the dense trio and / or one mw-exact variant")
    parser.add_argument("--mw-reference", action="store_true",
                        help="the mw variant's in-graph reference too (every chunk's graph alive: short lengths)")
    parser.add_argument("--row", type=int, default=0, help="the dataset row")
    parser.add_argument("--shared-prompt-groups", type=int, default=0,
                        help="dense and mw arms: also a group of this many rows sharing the row's prefix before its last "
                             "--end-tokens tokens, the group step against the mean of the single-row exact steps")
    parser.add_argument("--end-tokens", type=int, default=2048,
                        help="the second supervision mask: the row's last N valid tokens (0: the row's mask only)")
    parser.add_argument("--lora-b-std", default="0,0.01",
                        help="comma-separated LoRA B draws: 0 = zero (the launch state)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-snapshot", action="store_true",
                        help="dump the allocator history of every exact step next to --out")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    assert (args.variants_dir is None) != (args.config is None), "one of --variants-dir / --config"
    if args.config:
        return config_mode(args)

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    cfgs = {n: yaml.safe_load(Path(args.variants_dir, f"{n}.yaml").read_text()) for n in names}
    chunked = {n: chunked_config(cfg) for n, cfg in cfgs.items()}
    lengths = {cfg["data"]["max_length"] for cfg in cfgs.values()}
    assert len(lengths) == 1, lengths
    ctx = lengths.pop()
    datas = {json.dumps(cfg["data"], sort_keys=True) for cfg in cfgs.values()}
    assert len(datas) == 1, "the variants must share the data section (one row for every step)"
    stds = [float(s) for s in args.lora_b_std.split(",") if s.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {"ctx": ctx, "variants_dir": args.variants_dir, "row": args.row, "steps": {}, "pairs": {}}

    dense = [n for n in names if chunked[n].effective_arm == "dense"]
    mw = [n for n in names if chunked[n].effective_arm == "mw"]
    assert not dense or set(dense) == {"dense-unchunked", "dense-plain", "dense-exact"}, dense
    assert len(mw) <= 1, mw
    batch = masks = tokenizer = None

    def masks_for(batch):
        masks = {"own": None}
        if args.end_tokens > 0:
            masks[f"end{args.end_tokens}"] = end_mask(batch, args.end_tokens)
        return masks

    def record_step(variant, std, mask, step):
        results["steps"][f"{variant}|{std:g}|{mask}"] = step.row()
        report_step(ctx, variant, std, mask, step)

    def record_pair(arm, pair, std, mask, a, b):
        results["pairs"][f"{pair}|{std:g}|{mask}"] = report_pair(ctx, arm, pair, std, mask, a.grads, b.grads,
                                                                a.loss, b.loss)

    def snapshot(tag):
        if args.memory_snapshot and torch.cuda.is_available():
            torch.cuda.memory._dump_snapshot(str(out.with_suffix(f".{tag}.snapshot.pickle")))

    if args.memory_snapshot and torch.cuda.is_available():
        torch.cuda.memory._record_memory_history(max_entries=200000)

    if dense:
        cfg = cfgs["dense-exact"]
        student, tokenizer = load_student(cfg, chunked["dense-exact"], args.device)
        apply_trainer_checkpointing(student, cfg)
        schedule = schedule_for(cfg, str(out.parent / "trainer-dense"))
        accumulation = int(cfg["hf_trainer"]["gradient_accumulation_steps"])
        autocast = bool(cfg["hf_trainer"].get("bf16"))
        forward_kwargs = cfg["model"].get("forward_fn_kwargs", {})
        batch = load_batches(cfg, tokenizer, args.row, 1)[0]
        masks = masks_for(batch)
        for std in stds:
            set_lora_b(student, std)
            for mask_name, mask in masks.items():
                inputs = [with_mask(batch, mask)]
                steps = {}
                for variant in ("dense-unchunked", "dense-exact", "dense-plain"):
                    steps[variant] = run_step(student, chunked[variant], schedule, tokenizer, inputs, accumulation,
                                              autocast, forward_kwargs)
                    record_step(variant, std, mask_name, steps[variant])
                    if variant == "dense-exact":
                        snapshot(f"dense-exact.{std:g}.{mask_name}")
                record_pair("dense", "dense-exact-vs-dense-unchunked", std, mask_name, steps["dense-exact"],
                            steps["dense-unchunked"])
                record_pair("dense", "dense-plain-vs-dense-unchunked", std, mask_name, steps["dense-plain"],
                            steps["dense-unchunked"])
            if args.shared_prompt_groups > 0:
                # the shared-prompt group step (the prefix encoded once) against the mean of the rows' exact steps
                groups = args.shared_prompt_groups
                group = shared_prompt_group(batch, groups, args.end_tokens)
                singles = [run_step(student, chunked["dense-exact"], schedule, tokenizer, [{k: v[r : r + 1] for k, v in group.items()}],
                                    accumulation, autocast, forward_kwargs) for r in range(groups)]
                mean = StepResult(grads={k: sum(s.grads[k] for s in singles) / groups for k in singles[0].grads},
                                  loss=sum(s.loss for s in singles) / groups, logs={}, wall=sum(s.wall for s in singles),
                                  peak=max(s.peak for s in singles), backward=[])
                grouped = run_step(student, dataclasses.replace(chunked["dense-exact"], shared_prompt_groups=groups), schedule,
                                   tokenizer, [group], accumulation, autocast, forward_kwargs)
                record_step(f"dense-exact-group{groups}", std, "end", grouped)
                record_step(f"dense-exact-singles{groups}", std, "end", mean)
                record_pair("dense", f"dense-exact-group{groups}-vs-singles", std, "end", grouped, mean)
                print(result_line("speedup", ctx=ctx, groups=groups, singles_wall_s=mean.wall, group_wall_s=grouped.wall,
                                  speedup=mean.wall / max(grouped.wall, 1e-9), group_peak_gib=grouped.peak, singles_peak_gib=mean.peak))
        del student
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if mw:
        name = mw[0]
        cfg = cfgs[name]
        exact = chunked[name]
        assert exact.exact_carry_gradient, f"{name}: not an exact-gradient variant"
        truncated = dataclasses.replace(exact, exact_carry_gradient=False)
        student, tokenizer = load_student(cfg, exact, args.device)
        apply_trainer_checkpointing(student, cfg)
        schedule = schedule_for(cfg, str(out.parent / "trainer-mw"))
        accumulation = int(cfg["hf_trainer"]["gradient_accumulation_steps"])
        autocast = bool(cfg["hf_trainer"].get("bf16"))
        forward_kwargs = cfg["model"].get("forward_fn_kwargs", {})
        if batch is None:
            batch = load_batches(cfg, tokenizer, args.row, 1)[0]
            masks = masks_for(batch)
        for std in stds:
            set_lora_b(student, std)
            for mask_name, mask in masks.items():
                inputs = [with_mask(batch, mask)]
                exact_step = run_step(student, exact, schedule, tokenizer, inputs, accumulation, autocast,
                                      forward_kwargs)
                record_step(name, std, mask_name, exact_step)
                snapshot(f"{name}.{std:g}.{mask_name}")
                truncated_step = run_step(student, truncated, schedule, tokenizer, inputs, accumulation, autocast,
                                          forward_kwargs)
                record_step(f"{name}-truncated", std, mask_name, truncated_step)
                if args.mw_reference:
                    active = hinge_active(exact_step.logs, schedule) if "dms_memory_reads_prepass" in exact_step.logs else None
                    reference = in_graph_grads(student, exact, schedule, tokenizer, inputs[0], accumulation, autocast,
                                               active, forward_kwargs)
                    reference_step = StepResult(grads=reference, loss=float("nan"), logs={}, wall=0.0, peak=0.0,
                                                backward=[])
                    record_pair("mw", f"{name}-vs-in-graph", std, mask_name, exact_step, reference_step)
                    record_pair("mw", f"{name}-truncated-vs-in-graph", std, mask_name, truncated_step,
                                reference_step)
            if args.shared_prompt_groups > 0:
                # the mw group step against the mean of the rows' exact steps; the rows alone draw
                # their group's prompt noise too (shared_prompt_groups set)
                groups = args.shared_prompt_groups
                grouping = dataclasses.replace(exact, shared_prompt_groups=groups)
                group = shared_prompt_group(batch, groups, args.end_tokens)
                singles = [run_step(student, grouping, schedule, tokenizer, [{k: v[r : r + 1] for k, v in group.items()}],
                                    accumulation, autocast, forward_kwargs) for r in range(groups)]
                mean = StepResult(grads={k: sum(s.grads[k] for s in singles) / groups for k in singles[0].grads},
                                  loss=sum(s.loss for s in singles) / groups, logs={}, wall=sum(s.wall for s in singles),
                                  peak=max(s.peak for s in singles), backward=[])
                grouped = run_step(student, grouping, schedule, tokenizer, [group], accumulation, autocast, forward_kwargs)
                record_step(f"{name}-group{groups}", std, "end", grouped)
                record_step(f"{name}-singles{groups}", std, "end", mean)
                record_pair("mw", f"{name}-group{groups}-vs-singles", std, "end", grouped, mean)
                print(result_line("speedup", ctx=ctx, groups=groups, singles_wall_s=mean.wall, group_wall_s=grouped.wall,
                                  speedup=mean.wall / max(grouped.wall, 1e-9), group_peak_gib=grouped.peak, singles_peak_gib=mean.peak))
        del student

    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"GRADIENT CHECK DONE ctx={ctx} out={out}")


def config_mode(args) -> None:
    """The detached-carry gradient against the exact one on the config's rows."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    # one row per micro-step (load_batches): never the group step
    exact = chunked_config(cfg)
    assert exact.exact_carry_gradient, f"{args.config}: exact_carry_gradient is off"
    detached = dataclasses.replace(exact, exact_carry_gradient=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    student, tokenizer = load_student(cfg, exact, args.device)
    schedule = schedule_for(cfg, str(out.parent / "trainer-config-mode"))
    forward_kwargs = cfg["model"].get("forward_fn_kwargs", {})
    if args.checkpoint:
        load_checkpoint(student, exact, schedule, tokenizer, args.checkpoint, forward_kwargs)
    apply_trainer_checkpointing(student, cfg)
    batches = load_batches(cfg, tokenizer, args.row, args.rows)
    autocast = bool(cfg["hf_trainer"].get("bf16"))
    ctx = int(cfg["data"]["max_length"])
    label = "checkpoint" if args.checkpoint else "start"
    mask = f"rows{len(batches)}"
    steps = {}
    for name, chunked in (("exact", exact), ("detached", detached)):
        steps[name] = run_step(student, chunked, schedule, tokenizer, batches, len(batches), autocast, forward_kwargs)
        report_step(ctx, name, label, mask, steps[name])
    stats = report_pair(ctx, exact.effective_arm, "detached-vs-exact", label, mask, steps["detached"].grads,
                        steps["exact"].grads, steps["detached"].loss, steps["exact"].loss)
    out.write_text(json.dumps({"ctx": ctx, "config": args.config, "checkpoint": args.checkpoint, "row": args.row,
                               "rows": len(batches), "steps": {k: v.row() for k, v in steps.items()},
                               "pairs": {"detached-vs-exact": stats}}, indent=2) + "\n")
    if args.wandb_step is not None and os.environ.get("WANDB_RUN_ID"):
        import wandb

        run = wandb.init(id=os.environ["WANDB_RUN_ID"], resume="allow")
        run.log({"rl/grad_cos_detached": stats["all"]["cos"], "rl/grad_ratio_detached": stats["all"]["ratio"],
                 **{f"rl/grad_cos_detached_{fam}": stats[fam]["cos"] for fam in FAMILIES if fam in stats},
                 "train/global_step": args.wandb_step})
        run.finish()
    print(f"GRADIENT CHECK DONE ctx={ctx} out={out}")


if __name__ == "__main__":
    main()
