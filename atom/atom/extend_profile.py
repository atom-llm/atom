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

"""Step profiling of the real training entry point.

- ``ExtendProfileCallback``: attached by ``models.qwen3.train`` and
  ``scripts/rl_persistent.py`` only when the config carries
  ``experiment.profile_json`` (rl_persistent's fit also whenever
  ATOM_TORCH_PROFILE_STEP is set); records per-step wall time and peak device
  memory and dumps them with the trainer's log history.
- ``step_breakdown`` / ``format_breakdown``: a profiled step's device time
  by category and phase (``PROFILE`` lines).
- ``cache_tokenizer`` / ``cache_check``: the tokenizer whose hash keys a
  config's dataset caches, built as the train entry point builds it, and the
  check that a concatenated cache exists under it.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback

PROFILE_KEY = "profile_json"
# 1-based optimizer step wrapped in torch.profiler (0/unset = off); the
# key-averages tables go next to the profile json, rank 0's to stdout
PROFILE_STEP_ENV = "ATOM_TORCH_PROFILE_STEP"
PROFILE_TRACE_ENV = "ATOM_TORCH_PROFILE_TRACE"  # "1": also export the chrome trace (large)
PROFILE_ROWS = 40
PEAK_CENSUS_SITES = 40
# the census's total may differ from the step's peak allocated by this much (GiB): the replay takes
# each request at the allocator's 512-byte rounding, a block handed out whole can be larger
PEAK_CENSUS_GAP_GIB = 1 / 16

# the training loop's ranges (atom.training.engine) -> the step's phases
STEP_PHASES = {"chunk_sweep": "sweep", "chunk_forward": "forward", "tree_forward": "forward",
               "chunk_backward": "backward", "tree_backward": "backward"}
# sweep: the exact carry gradient's extra forward; ckpt: forward ops run inside the backward
# (activation-checkpoint recompute); other: outside the loop's ranges (optimizer, clipping,
# the work between chunks)
BREAKDOWN_COLUMNS = ("sweep", "forward", "ckpt", "backward", "other")
BREAKDOWN_ROWS = ("attention", "retention/scorer/gate", "carry", "gemm", "communication", "copy/memset",
                  "norm/elementwise/other")
# atom.chunked_training's chunked/<name> ranges; any other chunked/<name> is carry work
RANGE_CATEGORIES = {"attention": "attention", **{name: "retention/scorer/gate" for name in (
    "inchunk_retention", "carried_retention_grid", "carried_pair_logits", "scorer_query_accumulators",
    "gather_carried_noise", "noise", "eval_rule_bias", "memory_read_counts")}}
# work outside those ranges, by kernel name (CPU runs: by op name); the last row takes the rest
NAME_CATEGORIES = (
    ("attention", re.compile(r"_tiled_|flex|triton_tem_|fmha|flash")),
    ("gemm", re.compile(r"gemm|nvjet|xmma|cutlass|cublas|wgmma|splitK|^aten::(mm|addmm|bmm|baddbmm|linear)$")),
    ("communication", re.compile(r"nccl|^c10d::")),
    ("copy/memset", re.compile(r"^Memcpy|^Memset|CatArrayBatchedCopy|direct_copy|copy_kernel|FillFunctor"
                               r"|^aten::(copy_|_to_copy|clone|cat|fill_|zero_)$")),
)


class ExtendProfileCallback(TrainerCallback):
    """Per-step wall time and peak memory, written once at the end of
    training by the main process (peaks reduced across ranks). Per step it
    also records the micro-batch (substep) walls, prints one progress line
    and rewrites a rank-0 partial json, so a killed run still leaves
    numbers. With ATOM_TORCH_PROFILE_STEP=k
    the k-th optimizer step runs under torch.profiler: key-averages tables
    (device- and cpu-sorted, plus the chunk_forward/chunk_backward ranges
    of the training loop and the chunked/* ranges of atom.chunked_training;
    a range's device time covers the kernels launched inside it, so a
    function's backward is not in its range), a GPU-busy fraction and the
    step's breakdown by category and phase (step_breakdown: backward kernels
    attributed to their forward's range; ``self.breakdown``), per rank; on
    CUDA also the device's allocations live at the step's high-water mark by
    allocating site (peak_census over the allocator's trace of the step;
    ``self.peak_census``, its total's distance to the step's peak allocated
    in ``self.census_gap_gib``, the trace's length and its frees of unknown
    blocks in ``self.census_events``, ``self.census_unmatched``)."""

    def __init__(self, path: str, profile_step: int | None = None):
        self.path = Path(path)
        self.step_wall_s: list[float] = []
        self.peak_gib: list[float] = []
        self.substep_wall_s: list[list[float]] = []
        self._t0: float | None = None
        self._t_sub: float | None = None
        self._substeps: list[float] = []
        self.profile_step = (int(os.environ.get(PROFILE_STEP_ENV, "0") or 0)
                             if profile_step is None else int(profile_step))
        self._prof = None
        self.breakdown: dict | None = None  # step_breakdown of the profiled step
        self.peak_census: list | None = None  # peak_census of the profiled step
        self.census_gap_gib: float | None = None  # the step's peak allocated minus the census's total
        self.census_events = self.census_unmatched = 0
        self._census_before: dict | None = None  # the blocks live as the trace starts: {address: size}
        self._census_offset = 0  # the trace's entries before the step

    def on_step_begin(self, args, state, control, **kwargs):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._t0 = self._t_sub = time.perf_counter()
        self._substeps = []
        if self.profile_step and state.global_step + 1 == self.profile_step:
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)
            self._prof = profile(activities=activities, record_shapes=False,
                                 profile_memory=False, with_stack=False)
            self._prof.start()
            if torch.cuda.is_available():
                # every allocation and free of the step, each allocation with its Python stack
                torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python")
                device = torch.cuda.current_device()
                start = torch.cuda.memory._snapshot(device)
                self._census_before = dict(live_blocks(start, device))
                self._census_offset = len(start["device_traces"][device])

    def on_substep_end(self, args, state, control, **kwargs):
        now = time.perf_counter()
        self._substeps.append(now - (self._t_sub or now))
        self._t_sub = now

    def on_step_end(self, args, state, control, **kwargs):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
        else:
            peak = 0.0
        now = time.perf_counter()
        self.step_wall_s.append(now - (self._t0 or now))
        self.peak_gib.append(peak)
        # the last micro-batch ends with the optimizer step: its entry
        # includes it (the difference to the others = optimizer + sync)
        self._substeps.append(now - (self._t_sub or now))
        self.substep_wall_s.append(self._substeps)
        if self._prof is not None:
            if self._census_before is not None:
                device = torch.cuda.current_device()
                snapshot = torch.cuda.memory._snapshot(device)
                torch.cuda.memory._record_memory_history(enabled=None)
                events = snapshot["device_traces"][device][self._census_offset:]
                self.peak_census, self.census_unmatched = peak_census(events, self._census_before, sites=None)
                self.census_gap_gib = peak - self.peak_census[0][1]
                self.census_events, self._census_before = len(events), None
            self._finish_profiler(state)
        if state.is_world_process_zero:
            print(f"extend-profile step {len(self.step_wall_s)}: wall {self.step_wall_s[-1]:.1f}s "
                  f"peak {peak:.2f} GiB substeps {[round(v, 1) for v in self._substeps]}",
                  flush=True)
            self._write_partial(state)

    def _write_partial(self, state) -> None:
        import torch

        device_name = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.with_suffix(".partial.json").write_text(json.dumps({
            "rank0_only": True,
            "step_wall_s": [round(v, 3) for v in self.step_wall_s],
            "peak_gib": [round(v, 3) for v in self.peak_gib],
            "substep_wall_s": [[round(v, 3) for v in subs] for subs in self.substep_wall_s],
            "device_name": device_name,
            "profile_step": self.profile_step,
            "log_history": state.log_history,
        }, indent=2) + "\n")

    def _finish_profiler(self, state) -> None:
        import torch
        import torch.distributed as dist

        prof, self._prof = self._prof, None
        prof.stop()
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        stem = f"{self.path.with_suffix('')}.torchprof.step{self.profile_step}.rank{rank}"
        averages = prof.key_averages()
        blocks = []
        for key in ("self_device_time_total", "self_cpu_time_total"):
            try:
                table = averages.table(sort_by=key, row_limit=PROFILE_ROWS)
            except Exception as e:  # older sort-key names
                table = f"(table unavailable for {key}: {e!r})"
            blocks.append(f"# key averages sorted by {key}\n{table}")
        # device-side events only: CPU op rows (and the "## Call CompiledFxGraph"
        # wrappers) also carry self_device_time_total for the kernels they
        # launched, so summing every row over-counts the device time
        device_type = torch.autograd.DeviceType
        busy_s = sum(
            float(getattr(e, "self_device_time_total", 0.0) or 0.0)
            for e in averages
            if getattr(e, "device_type", None) == device_type.CUDA
        ) / 1e6
        wall = self.step_wall_s[-1]
        ranges = {e.key: (e.count, round(float(e.cpu_time_total) / 1e6, 1),
                          round(float(getattr(e, "device_time_total", 0.0) or 0.0) / 1e6, 1))
                  for e in averages
                  if e.key in STEP_PHASES or e.key.startswith("chunked/")}
        blocks.append(f"ranges (count, cpu_total_s, device_total_s): {ranges}")
        blocks.append(f"gpu_busy_s {busy_s:.1f} step_wall_s {wall:.1f} "
                      f"busy_frac {busy_s / wall if wall else 0.0:.2f} rank {rank}")
        self.breakdown = step_breakdown(prof)
        blocks.append("\n".join(format_breakdown(self.breakdown, f"step {self.profile_step} rank {rank}")))
        text = "\n\n".join(blocks) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{stem}.txt").write_text(text)
        if os.environ.get(PROFILE_TRACE_ENV) == "1":
            prof.export_chrome_trace(f"{stem}.trace.json")
        if state.is_world_process_zero:
            print(f"=== torch.profiler step {self.profile_step} rank {rank} ===\n{text}", flush=True)

    def on_train_end(self, args, state, control, **kwargs):
        import torch
        import torch.distributed as dist

        peaks = torch.tensor(self.peak_gib, dtype=torch.float64)
        walls = torch.tensor(self.step_wall_s, dtype=torch.float64)
        if dist.is_available() and dist.is_initialized():
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            peaks = peaks.to(device)
            walls = walls.to(device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            dist.all_reduce(walls, op=dist.ReduceOp.MAX)
        if not state.is_world_process_zero:
            return
        device_name, total_gib = None, None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            device_name, total_gib = props.name, props.total_memory / 2**30
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "step_wall_s": [round(v, 3) for v in walls.tolist()],
            "peak_gib": [round(v, 3) for v in peaks.tolist()],
            "device_name": device_name,
            "gpu_total_gib": total_gib,
            "world_size": dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1,
            "substep_wall_s": [[round(v, 3) for v in subs] for subs in self.substep_wall_s],
            "profile_step": self.profile_step,
            "log_history": state.log_history,
        }, indent=2) + "\n")


def _addressed_blocks(snapshot: dict, device: int):
    """The device's live allocations in an allocator snapshot: (address,
    block), a block's address its segment's plus the sizes of the blocks
    before it."""
    for segment in snapshot["segments"]:
        if segment["device"] != device:
            continue
        address = segment["address"]
        for block in segment["blocks"]:
            if block["state"] == "active_allocated":
                yield address, block
            address += block["size"]


def live_blocks(snapshot: dict, device: int) -> set[tuple[int, int]]:
    """(address, size) of each of the device's live allocations in an allocator snapshot."""
    return {(address, block["size"]) for address, block in _addressed_blocks(snapshot, device)}


def _block_size(requested: int) -> int:
    """The caching allocator's block for a request: 512-byte multiples (a trace entry records the request)."""
    return max(512, -(-requested // 512) * 512)


def peak_census(events: list, before: dict, sites: int | None = PEAK_CENSUS_SITES) -> tuple[list[tuple[str, float]], int]:
    """The allocations live at a step's high-water mark of allocated bytes, by the innermost frame
    in the repository's code ("<file>:<line> <function>", "other" when none): the allocator's trace
    of the step (``events``, the snapshot's device_traces entries) replayed from the blocks live
    as it began (``before``: {address: size}, "(before the step)": parameters, optimizer state). An
    "alloc" adds its block, a "free_requested" takes it off (the allocated-bytes statistic, not
    the reserved memory); an allocation without a Python frame is "(no Python frame, allocated
    in the step)": the autograd thread's, in the backward. ([(site, GiB)] with first the total, then
    the ``sites`` largest sites (None: every site) and the rest; the frees of blocks the replay
    does not hold, 0 when the trace is whole)."""
    live, total, best, at, unmatched = dict(before), sum(before.values()), sum(before.values()), -1, 0
    for i, event in enumerate(events):
        if event["action"] == "alloc":
            live[event["addr"]] = _block_size(event["size"])
            total += live[event["addr"]]
            if total > best:
                best, at = total, i
        elif event["action"] == "free_requested":
            size = live.pop(event["addr"], None)
            unmatched += size is None
            total -= size or 0
    live = {address: (size, None) for address, size in before.items()}
    for event in events[:at + 1]:
        if event["action"] == "alloc":
            live[event["addr"]] = (_block_size(event["size"]), event.get("frames") or [])
        elif event["action"] == "free_requested":
            live.pop(event["addr"], None)
    by_site = {}
    for size, frames in live.values():
        if frames is None:
            site = "(before the step)"
        elif not frames:
            site = "(no Python frame, allocated in the step)"
        else:
            frame = next((f for f in frames if re.search(r"/(atom|models|scripts)/", f["filename"])), None)
            site = "other" if frame is None else (
                f"{re.split(r'/atom/(?=atom/|models/|scripts/)', frame['filename'])[-1]}:{frame['line']} {frame['name']}")
        by_site[site] = by_site.get(site, 0) + size
    ranked = sorted(by_site.items(), key=lambda item: -item[1])
    shown = ranked if sites is None else ranked[:sites]
    rest = sum(size for _site, size in ranked[len(shown):])
    return [("(all live at the census)", best / 2**30)] + [
        (site, size / 2**30) for site, size in shown] + ([("(the rest)", rest / 2**30)] if rest else []), unmatched


def step_breakdown(prof) -> dict:
    """A profiled step's device time in seconds (without CUDA: the ops' self CPU
    time) by category (BREAKDOWN_ROWS) and phase (BREAKDOWN_COLUMNS). A kernel's
    phase is the loop range (STEP_PHASES) its launching op started in; inside the
    backward, work under a chunked/<name> range or an op that records an autograd
    node, below the backward node that runs it, is forward work run again (ckpt;
    no-grad work outside the ranges counts as backward). Its category is the
    innermost chunked/<name> range around it; for a backward node's kernels, the
    range around the forward op that recorded the node (same thread and sequence
    number); else its kernel's name (NAME_CATEGORIES)."""
    from torch.autograd import DeviceType

    events = list(prof.events())
    cuda = any(e.device_type == DeviceType.CUDA for e in events)
    cpu = [e for e in events if e.device_type == DeviceType.CPU]
    spans = sorted((e.time_range.start, e.time_range.end, STEP_PHASES[e.name]) for e in cpu if e.name in STEP_PHASES)
    starts = [s[0] for s in spans]
    forward_ops: dict = {}
    for e in cpu:
        if e.sequence_nr >= 0 and not e.fwd_thread:
            forward_ops.setdefault((e.thread, e.sequence_nr), e)

    def is_node(e):
        return e.name.startswith("autograd::engine::evaluate_function")

    def range_of(e):
        while e is not None and not is_node(e):
            if e.name.startswith("chunked/"):
                return RANGE_CATEGORIES.get(e.name[len("chunked/"):], "carry")
            e = e.cpu_parent
        return None

    def classify(e):  # (category or None, launched by a backward node)
        category, forward = range_of(e), False
        while e is not None:
            if is_node(e):
                if forward or category is not None:
                    return category, False
                return range_of(forward_ops.get((e.fwd_thread, e.sequence_nr))), True
            forward = forward or (e.sequence_nr >= 0 and not e.fwd_thread)
            e = e.cpu_parent
        return category, False

    table = {row: dict.fromkeys(BREAKDOWN_COLUMNS, 0.0) for row in BREAKDOWN_ROWS}
    for e in cpu:
        items = [(k.name, k.duration) for k in e.kernels] if cuda else [(e.name, e.self_cpu_time_total)]
        if not any(us for _name, us in items):
            continue
        category, backward = classify(e)
        i = bisect.bisect_right(starts, e.time_range.start) - 1
        phase = spans[i][2] if i >= 0 and e.time_range.start <= spans[i][1] else "other"
        column = ("backward" if backward else "ckpt") if phase == "backward" else phase
        for name, us in items:
            row = category or next((r for r, pattern in NAME_CATEGORIES if pattern.search(name)), BREAKDOWN_ROWS[-1])
            table[row][column] += us / 1e6
    busy = (sum(e.time_range.end - e.time_range.start for e in events if e.device_type == DeviceType.CUDA) if cuda
            else sum(e.self_cpu_time_total for e in cpu)) / 1e6
    return {"unit": "device" if cuda else "cpu", "table": table, "busy_s": busy,
            "attributed_s": sum(sum(row.values()) for row in table.values())}


def format_breakdown(breakdown: dict, title: str) -> list[str]:
    """step_breakdown as ``PROFILE`` lines: seconds per category and phase, totals."""
    table = breakdown["table"]
    cols = BREAKDOWN_COLUMNS + ("total",)
    lines = [f"PROFILE {title}: {breakdown['unit']} seconds by category and phase (sweep: the exact carry "
             "gradient's extra forward; ckpt: activation-checkpoint recompute; other: outside the loop's ranges)",
             "PROFILE " + "category".ljust(24) + "".join(c.rjust(10) for c in cols)]
    for row in BREAKDOWN_ROWS + ("total",):
        values = ([sum(table[r][c] for r in BREAKDOWN_ROWS) for c in BREAKDOWN_COLUMNS] if row == "total"
                  else [table[row][c] for c in BREAKDOWN_COLUMNS])
        lines.append("PROFILE " + row.ljust(24) + "".join(f"{v:10.3f}" for v in values + [sum(values)]))
    busy, attributed = breakdown["busy_s"], breakdown["attributed_s"]
    lines.append(f"PROFILE busy {busy:.3f} s, attributed {attributed:.3f} s "
                 f"({100 * attributed / busy if busy else 0.0:.1f}%)")
    return lines


def cache_tokenizer(cfg: dict[str, Any]):
    """The ConfiguredTokenizer whose hash keys the profile's dataset caches,
    built exactly as models/qwen3/train.py builds it (tokenizer source, chat
    kwargs, then assistant masking, which adds the span marker to the hash:
    without the masking step the hash is one no stage writes)."""
    from atom.training import data as rf
    from atom.training import engine

    model_cfg = cfg["model"]
    tokenizer = engine.get_tokenizer(engine.ModelArguments(
        model_name_or_path=model_cfg["name"],
        tokenizer_name_or_path=model_cfg.get("tokenizer_name"),
    ))
    data_cfg = cfg["data"]
    configured = rf.ConfiguredTokenizer(
        tokenizer=tokenizer,
        apply_chat_template_kwargs=data_cfg.get("tokenizer_kwargs", {}),
        encode_kwargs={},
    )
    rf.configure_assistant_masking(data_cfg, configured, cfg["hf_trainer"])
    return configured


def cache_check(config_path: str) -> dict[str, Any]:
    """Locate the profile blend's concatenated cache for the config's
    tokenizer (the prep gate). Raises if no stage has written it."""
    from atom.training import data as rf

    cfg = yaml.safe_load(open(config_path))
    configured = cache_tokenizer(cfg)
    base = rf.LongMIT128K._get_cache_base_path()
    concat = sorted(p for p in base.glob(f"concatenated/{configured.get_hash()}/*") if p.is_dir())
    report = {
        "cache_base": str(base),
        "tokenizer_hash": configured.get_hash(),
        "assistant_mask_enabled": configured.assistant_mask_enabled,
        "concatenated_dirs": [p.name for p in concat],
    }
    if not concat:
        raise AssertionError(f"no concatenated cache for the profile tokenizer: {report}")
    return report


def profile_callbacks(cfg: dict[str, Any]) -> list[TrainerCallback]:
    """The callback list for a config: empty unless experiment.profile_json
    is set, so every existing recipe is unaffected."""
    path = (cfg.get("experiment") or {}).get(PROFILE_KEY)
    return [ExtendProfileCallback(path)] if path else []
