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
"""Whether a multi-window student still holds what the question reads (a diagnostic, forward only).

    python scripts/evidence_probe.py --model <student dir> --tasks golong_mrcr golong_corpusqa \\
        --out <rows.jsonl> [--ids <ids.json>] [--obs 256] [--prefill-chunk 8192] [--data-root <dir>]

Per item, the prompt the GoLong evaluation renders (atom.eval.golong.load_golong_task):

- a dense pass of the student (eviction off, the same weights): per layer and KV head, the attention
  the question's positions pay to every earlier position, averaged over those queries and over the
  query heads of the KV head. The question's positions: from the last user turn to the prompt's end,
  at most --obs (a prompt of one user turn: its last --obs positions);
- the evaluation rule's prefill (eviction on, chunked as the SGLang rows): the positions each layer
  and head still holds at the prompt's end (the multi-window cache's orig_pos).

One row per item: the evicted mass (the share of the question's attention on earlier positions that
lands on positions no longer held), over all layer x head slices weighted by their attention to the
earlier positions, and its unweighted mean, median and 90th percentile and per-layer means; the held
share of the earlier positions. MRCR also: the target response (the gold answer without its prefix,
found in the prompt): its held share, the share of slices holding at least 90% of it, its held runs
per slice, the question's attention on it, and the held share of the other assistant turns.
--ids: {task: [item ids]}, only those tasks and items (default: every item). Lines: "PROBE <task> <id> ..." per item,
"PROBE <task> SUMMARY ..." per task, "EVIDENCE PROBE DONE".

--lifetimes: when each position leaves the memory, for a multi-window or a one-shot student (forward only, no
dense pass; --out is a directory):

    python scripts/evidence_probe.py --lifetimes --model <student dir> --tasks golong_mrcr golong_lbv2 \\
        --out <dir> [--per-task 64] [--full-ids <ids.json>] [--ids <ids.json>] [--prefill-chunk 8192]

The held positions of every layer and head are read after each chunk of the evaluation rule's prefill, so a
position's release point is the index of the first chunk at whose end it is no longer held (the number of chunks:
held at the prompt's end). A task whose evaluation runs under a RoPE recipe (atom.eval.golong.SPECS) runs under it.
--per-task N: the N items at evenly spaced ranks of the prompt's length in characters; --full-ids names items
(added to the selection) whose release points are written in full. Outputs:

- rows.jsonl, one row per item: the prompt's tokens, the chunks' ends, the held share at the end, the entries held
  after every chunk (mean over layers and heads); MRCR: the target's and the assistant turns' token spans, the
  target's held share;
- <task>.npz, arrays stacked over the task's items (ids): age_written [items, ages] and age_held [items, layers,
  heads, ages], the positions and those still held at the end by age (distance to the prompt's end in windows:
  0, 1, 2-3, 4-7, ...); survived [items, layers, heads, ages], the released positions by the chunks they outlived
  (same bins), and never [items, layers, heads], the positions held at the end; occupancy [items, times, origins],
  the entries held (summed over layers and heads) from each 64th of the prompt when the prefill is through each
  64th (the mean over the chunks ending in it; observed [items, times]: how many do), and head_occupancy [layers,
  heads, times, origins], its per-head form as a share of the prompt summed over items (head_observed [times]: the
  items with a chunk ending there);
- full/<task>.<id>.meta.npz (input ids, the tokens' character offsets, the chunks' ends, the MRCR spans) and
  full/<task>.<id>.layers<a>-<b>.npz (release [layers, heads, tokens]), split so that no file passes 40 MB.

Lines: "LIFE <task> <id> ..." per item, "LIFE <task> SUMMARY ..." per task, "LIFETIMES DONE".
"""

import argparse
import bisect
import gc
import json
import math
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BINS, AGES, FILE_BYTES = 64, 13, 40 * 2**20


def question_attention(model, input_ids: torch.Tensor, start: int) -> torch.Tensor:
    """[layers, kv heads, start]: the attention of positions [start, n) over positions [0, start) in
    a dense pass, averaged over those queries and the query heads of each KV head."""
    n = input_ids.shape[1]
    out, hooks = [None] * len(model.model.layers), []

    def hook(i):
        def pre(module, args, kwargs):
            queries, keys = module.project(kwargs["pre_attn_norm_hidden_states"], kwargs["post_attn_norm_hidden_states"],
                                           kwargs["position_embeddings"], None)[:2]
            kv_heads, dim = keys.shape[1], keys.shape[-1]
            # queries come as [batch * kv heads, seq, query heads per kv head, head_dim] (atom.core.prepare_attention_input)
            q = queries.view(-1, kv_heads, n, queries.shape[2], dim)[0, :, start:].float().permute(0, 2, 1, 3)
            scores = torch.einsum("hgqd,hkd->hgqk", q, keys[0].float()) / math.sqrt(dim)
            future = torch.arange(n, device=keys.device)[None, :] > torch.arange(start, n, device=keys.device)[:, None]
            out[i] = scores.masked_fill_(future, float("-inf")).softmax(-1)[..., :start].mean(dim=(1, 2))
        return pre

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(hook(i), with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=input_ids, past_key_values=model.get_cache(max_context_length=max(n, model.config.max_position_embeddings)),
                  use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(out).cpu()


def held_positions(model, input_ids: torch.Tensor, chunk: int) -> torch.Tensor:
    """[layers, kv heads, n] bool: the positions each layer and head holds after the evaluation
    rule's prefill (chunked when ``chunk``)."""
    from atom.attention_prefill import prefill_in_chunks
    from atom.cache_multi_window import AtomMultiWindowCacheLayer

    n = input_ids.shape[1]
    cache = model.get_cache(max_context_length=max(n, model.config.max_position_embeddings))
    with torch.no_grad():
        if chunk:
            prefill_in_chunks(model, input_ids, None, cache, chunk)
        else:
            model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    window, held = model.config.dms_window_size, []
    for layer in cache.layers:
        assert isinstance(layer, AtomMultiWindowCacheLayer), f"not a multi-window layer: {type(layer).__name__}"
        mask = torch.zeros(layer.cache_seq_lengths.numel(), n, dtype=torch.bool)
        for row, count in enumerate(layer.cache_seq_lengths.tolist()):
            positions = layer.orig_pos[row, :count].long().cpu()
            assert positions.unique().numel() == count and int(positions.max()) < n, (row, count)
            mask[row, positions] = True
        # no crossing has reached the last window yet: all of it is held
        assert bool(mask[:, max(0, n - window):].all()), "the last window is not held: the cache reading is wrong"
        held.append(mask)
    return torch.stack(held)


def chunk_ends(n: int, chunk: int) -> list[int]:
    """Where the chunks of atom.attention_prefill.prefill_in_chunks end (the first takes the remainder)."""
    return list(range(n - (n - 1) // chunk * chunk, n + 1, chunk)) if chunk else [n]


def release_points(model, input_ids: torch.Tensor, chunk: int):
    """(release [layers, kv heads, n], occupancy [chunks, layers, kv heads, BINS], sizes [chunks, layers, kv heads]):
    per position the first chunk of the evaluation rule's prefill at whose end the layer and head no longer
    hold it (the number of chunks: held at the prompt's end); after every chunk the entries held from each
    BINS-th of the prompt, and their count. Read from the cache after each of the prefill's model calls."""
    from atom.attention_prefill import prefill_in_chunks
    from atom.cache_multi_window import AtomMultiWindowCacheLayer

    n, device, window = input_ids.shape[1], input_ids.device, model.config.dms_window_size
    ends = chunk_ends(n, chunk)
    cache = model.get_cache(max_context_length=max(n, model.config.max_position_embeddings))
    heads, layers = model.config.num_key_value_heads, len(model.model.layers)
    release = torch.full((layers, heads, n), len(ends), dtype=torch.int16, device=device)
    occupancy = torch.zeros(len(ends), layers, heads, BINS, device=device)
    sizes = torch.zeros(len(ends), layers, heads, dtype=torch.long, device=device)
    origin = torch.arange(n, device=device) * BINS // n
    done = [0]

    def read(_module, _args, _output):
        c, end = done[0], ends[done[0]]
        for i, layer in enumerate(cache.layers):
            assert isinstance(layer, AtomMultiWindowCacheLayer), f"not a multi-window layer: {type(layer).__name__}"
            lengths = layer.cache_seq_lengths.to(device).long()
            positions = layer.orig_pos.to(device).long()
            rows, slots = (torch.arange(positions.shape[1], device=device)[None, :] < lengths[:, None]).nonzero(as_tuple=True)
            mask = torch.zeros(heads, end, dtype=torch.bool, device=device)
            mask[rows, positions[rows, slots]] = True
            assert torch.equal(mask.sum(1), lengths), "the cache holds a position twice"
            # no crossing has reached the last window yet: all of it is held
            assert bool(mask[:, max(0, end - window):].all()), "the last window is not held: the cache reading is wrong"
            seen = release[i, :, :end]
            assert not bool((mask & (seen < c)).any()), "a released position is held again"
            seen[~mask & (seen == len(ends))] = c
            occupancy[c, i].scatter_add_(1, origin[:end].expand(heads, end), mask.float())
            sizes[c, i] = lengths
        done[0] += 1

    hook = model.register_forward_hook(read)
    try:
        with torch.no_grad():
            if chunk:
                prefill_in_chunks(model, input_ids, None, cache, chunk)
            else:
                model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        hook.remove()
    assert done[0] == len(ends), (done[0], len(ends))
    return release, occupancy, sizes


def log_bin(x: torch.Tensor) -> torch.Tensor:
    """0, 1, 2-3, 4-7, ... -> 0, 1, 2, 3, ... (the last of the AGES bins is open)."""
    return torch.where(x > 0, x.clamp(min=1).float().log2().floor().long() + 1, 0).clamp(max=AGES - 1)


def reductions(release: torch.Tensor, occupancy: torch.Tensor, ends: list[int], window: int) -> dict:
    """One item's arrays of <task>.npz from its release points (the module docstring names them)."""
    layers, heads, n = release.shape
    device, chunks = release.device, len(ends)
    position = torch.arange(n, device=device)
    age = log_bin((n - 1 - position) // window).expand(layers, heads, n)
    held = release == chunks
    written = torch.searchsorted(torch.tensor(ends, device=device), position, right=True)
    outlived = log_bin(release.long() - written)
    count = lambda index, weight: torch.zeros(layers, heads, AGES, device=device).scatter_add_(2, index, weight.float())  # noqa: E731
    time = (torch.tensor(ends, device=device) * BINS - 1) // n
    observed = torch.bincount(time, minlength=BINS)
    per_head = torch.zeros(BINS, layers, heads, BINS, device=device).index_add_(0, time, occupancy)
    per_head = (per_head / observed.clamp(min=1)[:, None, None, None]).permute(1, 2, 0, 3)
    return {"age_written": torch.bincount(age[0, 0], minlength=AGES), "age_held": count(age, held),
            "survived": count(outlived, ~held), "never": held.sum(-1), "occupancy": per_head.sum((0, 1)),
            "observed": observed, "head_occupancy": per_head / n}


def write_full(folder: Path, name: str, release: torch.Tensor, chunks: int, meta: dict) -> None:
    """One item's release points in full: layer groups of at most FILE_BYTES before compression."""
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    array = release.cpu().numpy().astype(np.uint8 if chunks < 256 else np.uint16)
    group = max(1, FILE_BYTES // array[0].nbytes)
    assert array[0].nbytes <= FILE_BYTES, "one layer passes the file limit"
    paths = [folder / f"{name}.meta.npz"]
    np.savez_compressed(paths[0], **meta)
    for a in range(0, len(array), group):
        paths.append(folder / f"{name}.layers{a}-{min(a + group, len(array)) - 1}.npz")
        np.savez_compressed(paths[-1], release=array[a:a + group])
    print(f"LIFE FULL {name} files {len(paths)} raw {array.nbytes / 2**20:.1f} MiB written "
          f"{sum(p.stat().st_size for p in paths) / 2**20:.1f} MiB largest {max(p.stat().st_size for p in paths) / 2**20:.1f} MiB", flush=True)


def lifetimes(args) -> int:
    import numpy as np
    from transformers import AutoTokenizer

    from atom.eval import golong
    from atom.rope import rope_scaling_overrides
    from sglang_atom.plugin import GATE_ONLY
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    wanted = json.loads(Path(args.ids).read_text()) if args.ids else {}
    full = json.loads(Path(args.full_ids).read_text()) if args.full_ids else {}
    assert set(full) <= set(args.tasks), f"--full-ids names tasks outside --tasks: {sorted(set(full) - set(args.tasks))}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    student, loaded = None, None
    with open(out / "rows.jsonl", "w") as f:
        for task in args.tasks:
            items, _scorer, defaults = golong.load_golong_task(task, tokenizer, args.data_root)
            keep, dump = {str(i) for i in wanted.get(task, [])}, {str(i) for i in full.get(task, [])}
            if wanted and not keep:  # an ids file names the tasks to probe
                print(f"LIFE {task} SKIPPED: not in --ids", flush=True)
                continue
            items = sorted((it for it in items if not keep or str(it["meta"].get("id")) in keep),
                           key=lambda it: (len(it["text"]), str(it["meta"].get("id"))))
            if args.per_task and args.per_task < len(items):
                ranks = {round(i * (len(items) - 1) / max(1, args.per_task - 1)) for i in range(args.per_task)}
                items = [it for rank, it in enumerate(items) if rank in ranks or str(it["meta"].get("id")) in dump]
            assert items, f"{task}: no item selected"
            assert dump <= {str(it["meta"].get("id")) for it in items}, f"{task}: --full-ids names items not selected"
            recipe = defaults.get("rope_scaling")
            if student is None or loaded != recipe:  # the evaluation's RoPE recipe for this task
                student = None
                gc.collect()
                config = Qwen3ForCausalLMAtom.config_class.from_pretrained(args.model)
                student = Qwen3ForCausalLMAtom.from_pretrained(
                    args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                    **(rope_scaling_overrides(config, recipe) if recipe else {}),
                    # a one-shot student is saved with the multi-window path off: on it as the serving plugin loads it
                    **({} if config.dms_multi_window_enabled else GATE_ONLY)).to(device).eval()
                loaded = recipe
            window, stacked, head_occupancy, head_observed, rows = student.config.dms_window_size, {}, 0, 0, []
            for item in items:
                text, item_id = item["text"], str(item["meta"].get("id"))
                enc = tokenizer(text, return_offsets_mapping=True)
                ids = torch.tensor([enc["input_ids"]], device=device)
                n, ends = ids.shape[1], chunk_ends(ids.shape[1], args.prefill_chunk)
                release, occupancy, sizes = release_points(student, ids, args.prefill_chunk)
                reduced = reductions(release, occupancy, ends, window)
                head_occupancy = head_occupancy + reduced.pop("head_occupancy")
                head_observed = head_observed + (reduced["observed"] > 0).long()
                for key, value in reduced.items():
                    stacked.setdefault(key, []).append(value.cpu().numpy())
                held = release == len(ends)
                row = {"task": task, "id": item_id, "prompt_tokens": n, "chunk": args.prefill_chunk, "ends": ends,
                       "held_share": round(float(held.float().mean()), 4),
                       "entries_held": [round(float(v), 1) for v in sizes.float().mean((1, 2))]}
                meta = {"input_ids": np.asarray(enc["input_ids"], dtype=np.int32), "ends": np.asarray(ends),
                        "offsets": np.asarray(enc["offset_mapping"], dtype=np.int32), "window": window}
                if task.startswith("golong_mrcr"):
                    bounds = ([s for s, _e in enc["offset_mapping"]], [e for _s, e in enc["offset_mapping"]])
                    target = item["gold"]["answer"].removeprefix(item["gold"]["prefix"]).strip()
                    at = text.find(target) if target else -1
                    a, b = char_span(bounds, at, at + len(target)) if at >= 0 else (0, 0)
                    row.update(target=[a, b], turns=[list(span) for span in spans(text, bounds, "<|im_start|>assistant\n", "<|im_end|>")],
                               target_held=round(float(held[:, :, a:b].float().mean()), 4) if b > a else None)
                    meta.update(target=np.asarray(row["target"]), turns=np.asarray(row["turns"]).reshape(-1, 2))
                if item_id in dump:
                    write_full(out / "full", f"{task}.{re.sub(r'[^A-Za-z0-9_-]', '_', item_id)}", release, len(ends), meta)
                del release, occupancy, sizes, held, ids
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"LIFE {task} {item_id} tokens {n} chunks {len(ends)} held {row['held_share']} "
                      f"entries {row['entries_held'][-1]}", flush=True)
            np.savez_compressed(out / f"{task}.npz", ids=np.asarray([r["id"] for r in rows]),
                                prompt_tokens=np.asarray([r["prompt_tokens"] for r in rows]), window=window, chunk=args.prefill_chunk,
                                head_occupancy=head_occupancy.cpu().numpy(), head_observed=head_observed.cpu().numpy(),
                                **{key: np.stack(values) for key, values in stacked.items()})
            print(f"LIFE {task} SUMMARY items {len(rows)} held {round(sum(r['held_share'] for r in rows) / len(rows), 4)} "
                  f"file {(out / f'{task}.npz').stat().st_size / 2**20:.2f} MiB", flush=True)
    print("LIFETIMES DONE", flush=True)
    return 0


def runs(mask: torch.Tensor) -> torch.Tensor:
    """Held runs per slice of a [..., m] bool mask."""
    m = mask.int()
    return m[..., :1] + (m[..., 1:] - m[..., :-1]).clamp(min=0).sum(-1, keepdim=True)


def spans(text: str, bounds, opening: str, closing: str) -> list[tuple[int, int]]:
    """Token spans [a, b) of the contents between each ``opening`` and the next ``closing``."""
    found, at = [], text.find(opening)
    while at >= 0:
        a, b = at + len(opening), text.find(closing, at + len(opening))
        if b < 0:
            break
        found.append(char_span(bounds, a, b))
        at = text.find(opening, b)
    return found


def char_span(bounds, a: int, b: int) -> tuple[int, int]:
    """The tokens overlapping characters [a, b) (``bounds``: the tokens' start and end characters, in order)."""
    first, last = bisect.bisect_right(bounds[1], a), bisect.bisect_left(bounds[0], b)
    return (first, last) if last > first else (0, 0)


def item_row(task: str, item: dict, ids, bounds, text: str, mass: torch.Tensor, held: torch.Tensor, start: int) -> dict:
    """One item's row from its question attention ([layers, heads, start]) and held mask ([layers, heads, n])."""
    before = held[:, :, :start].float()
    context = mass.sum(-1)
    evicted = (mass * (1 - before)).sum(-1)
    per_slice = evicted / context.clamp_min(1e-12)
    flat = per_slice.flatten()
    row = {"task": task, "id": str(item["meta"].get("id")), "prompt_tokens": int(ids.shape[1]), "question_tokens": ids.shape[1] - start,
           "evicted_mass": round(float(evicted.sum() / context.sum()), 4), "evicted_mass_mean": round(float(flat.mean()), 4),
           "evicted_mass_median": round(float(flat.median()), 4), "evicted_mass_p90": round(float(torch.quantile(flat, 0.9)), 4),
           "evicted_mass_per_layer": [round(float(v), 4) for v in per_slice.mean(1)],
           "context_attention": round(float(context.mean()), 4), "held_share": round(float(before.mean()), 4)}
    if task.startswith("golong_mrcr"):
        target = item["gold"]["answer"].removeprefix(item["gold"]["prefix"]).strip()
        at = text.find(target) if target else -1
        if at >= 0:
            a, b = char_span(bounds, at, at + len(target))
            kept = held[:, :, a:b]
            share = kept.float().mean(-1)
            others = [held[:, :, s:e].float().mean() for s, e in spans(text, bounds, "<|im_start|>assistant\n", "<|im_end|>")
                      if a < b and e > s and e <= start and not (s <= a < e)]
            row.update(target_tokens=b - a, target_held=round(float(share.mean()), 4),
                       target_slices_held_90=round(float((share >= 0.9).float().mean()), 4),
                       target_runs=round(float(runs(kept).float().mean()), 2),
                       target_question_attention=round(float(mass[:, :, a:min(b, start)].sum(-1).mean()), 4),
                       other_turns_held=round(float(torch.stack(others).mean()), 4) if others else None)
        else:
            row["target_tokens"] = 0  # the target is not in the prompt (truncated or reformatted)
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the multi-window student directory")
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--out", required=True, help="the rows (jsonl); --lifetimes: the output directory")
    parser.add_argument("--lifetimes", action="store_true", help="the release point of every position instead (forward only)")
    parser.add_argument("--per-task", type=int, default=0, help="--lifetimes: this many items per task, evenly spaced by prompt length")
    parser.add_argument("--full-ids", default=None, help="--lifetimes: {task: [item ids]} (json) written in full")
    parser.add_argument("--ids", default=None, help="{task: [item ids]} (json): only those tasks and items; default every item")
    parser.add_argument("--obs", type=int, default=256, help="at most this many question positions")
    parser.add_argument("--prefill-chunk", type=int, default=8192, help="the eviction pass's chunked prefill (0: single shot)")
    parser.add_argument("--data-root", default=None, help="the GoLong evaluation's data (default: GOLONG_DATA)")
    args = parser.parse_args(argv)
    if args.lifetimes:
        return lifetimes(args)
    from transformers import AutoTokenizer

    from atom.eval import golong
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    student = Qwen3ForCausalLMAtom.from_pretrained(args.model, dtype=dtype).to(device).eval()
    assert student.config.dms_multi_window_enabled, "the probe reads the multi-window cache: a multi-window student"
    dense = Qwen3ForCausalLMAtom.from_pretrained(args.model, dtype=dtype, dms_disable_eviction=True).to(device).eval()
    wanted = json.loads(Path(args.ids).read_text()) if args.ids else {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for task in args.tasks:
            items, _scorer, _defaults = golong.load_golong_task(task, tokenizer, args.data_root)
            keep = {str(i) for i in wanted.get(task, [])}
            if wanted and not keep:  # an ids file names the tasks to probe
                print(f"PROBE {task} SKIPPED: not in --ids", flush=True)
                continue
            items = [it for it in items if not keep or str(it["meta"].get("id")) in keep]
            assert items, f"{task}: no item selected"
            rows = []
            for item in items:
                text = item["text"]
                enc = tokenizer(text, return_offsets_mapping=True)
                ids = torch.tensor([enc["input_ids"]], device=device)
                bounds = ([s for s, _e in enc["offset_mapping"]], [e for _s, e in enc["offset_mapping"]])
                last_user = text.rfind("<|im_start|>user")
                first = char_span(bounds, last_user, last_user + 1)[0] if last_user > 0 else 0
                start = max(ids.shape[1] - args.obs, first)
                mass = question_attention(dense, ids, start)
                held = held_positions(student, ids, args.prefill_chunk)
                row = item_row(task, item, ids, bounds, text, mass, held, start)
                # the passes' caches hold reference cycles: free them before the next item's prompt
                del mass, held, ids
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"PROBE {task} {row['id']} tokens {row['prompt_tokens']} evicted mass {row['evicted_mass']} "
                      f"held {row['held_share']}" + (f" target held {row.get('target_held')}" if "target_held" in row else ""), flush=True)
            mean = lambda key: round(sum(r[key] for r in rows if r.get(key) is not None) / max(1, sum(r.get(key) is not None for r in rows)), 4)  # noqa: E731
            print(f"PROBE {task} SUMMARY items {len(rows)} evicted mass {mean('evicted_mass')} held {mean('held_share')}"
                  + (f" target held {mean('target_held')} slices >= .9 {mean('target_slices_held_90')}"
                     if task.startswith("golong_mrcr") else ""), flush=True)
    print("EVIDENCE PROBE DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
