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
"""GoLongRL's long-context protocol (atom/eval/golong.py) served by SGLang: one row per
(model, task), with the KV memory the engine actually used and the requests' latencies.

--arm dense serves the model on stock SGLang; --arm mw or sw serves a student on the plugin's
memory (sglang_atom: the multi-window memory, sw on its one-shot path), its own eviction policy;
--arm swa serves the train-free sliding window with sinks SWA(--swa-window W, --swa-sinks s) on the
plugin's one-shot path: a fixed-policy model (the base weights, the gate closing every key: models.qwen3.extract
--start) at window W - s, its first s positions kept (sglang_atom.core.Rule.sinks). --arm snapkv
serves SnapKV on the same model with its gate open: every key kept through the prefill, then each
prompt compacted to --snapkv-frac of its tokens at the request's first decode step
(sglang_atom.core.Rule.snapkv), every decoded token kept.
--arm memagent serves a MemAgent policy (scripts/rl_memagent.py's arm, --config its RL config) as
dense, on stock SGLang: an item is one conversation of the arm (scripts/memagent_decode_probe.py:
the item's messages read in chunks, each turn rewriting a text memory, a final turn answering from
the problem and the memory; chunk, memory, problem room and memory turns from the config's
``memagent`` block), a turn a request, every item's conversation in flight at once. Its final turn
takes the protocol's budget and no item's final template asks for a box (every task's question
names its own answer format); a row's request holds the conversation: the tokens generated over
its turns (the answer's alone in answer_tokens), the tokens the engine read (processed_tokens),
its largest turn (live_tokens_peak), the time to the answer's first token.
The items, their prompts and input cuts, the sampling (their temperature and top-p, top-k from the
model's generation_config.json), the 51200-token budget under the
182272-token horizon (each item: min(budget, horizon - its prompt)), the scorers and the
aggregation are golong.py's; the row file holds overall and predictions (with the responses of the
judged tasks, which atom.eval.golong_judge scores) and has a <row>.tokens.npz sidecar of the
generated ids.

Every task's requests go to the engine at once, streamed, and SGLang admits as many as its memory
holds (the batch size its own, below the largest task's item count): its largest decode batch over
the task (the plugin's round report) is the row's measured capacity when the task holds more items
than fit, and each request's retractions are kept (a SnapKV row has none: a re-prefill would compact
the generated tokens too); a request's first-token time (queueing and prefill) and its decode time
per token come from the stream, the row's peak KV
memory in use from the plugin's report at the round's end (sglang_atom.plugin.memory_report: the
'atom' memory's slots and pages for a student, SGLang's live tokens for dense) and, for a student,
the round's decode reads (kept and dense, summed over its requests' decode steps: the row's
compression_ratio_reads), read from this
process's own log (--log: the file its stdout goes to, where the scheduler prints too).

--serving-lengths L .. replaces the tasks by a serving sweep on the same engine: latency at a
matched load and capacity against the prompt length, one row per length
(<name>.serving_mrcr_<L>.<variant>.seed<seed>.json). A length's prompts are distinct MRCR
conversations longer than it, each cut to about L tokens by the benchmark's own cut (mrcr_truncate),
at the model's own positions, or, when the longest length passes them, under the YaRN recipe of the
shortest MRCR task that reaches it (one engine, one recipe for every length of the run). A load sends n of them at once, each generating exactly
--max-new-tokens tokens (the end-of-sequence token ignored), so the requests the engine holds decode
together from the last one's first token to the end: the load's steady decode time per token is
measured in that span (None when the engine never held all n at once), beside the first-token times,
the generated tokens per second and the load's memory report. The loads of a length are
--in-flight n .. and, with --capacity-tokens T, one of T // L requests, more than the memory holds:
its largest decode batch (the report's) is the requests the reservation admits at that length
(SGLang admits a prompt whose whole length fits the free memory uncompressed; with --chunk-admission
a student's prompt enters by chunk, sglang_atom.allocator, and the row says so). An
unrecorded load of two requests comes first at each length (an engine's first batch of several
requests may compile). With --arm memagent a request is one conversation of the arm over the cut
MRCR conversation, at the model's own positions at every length: each memory turn generates
exactly the config's memagent.turn_max_tokens and the final turn --max-new-tokens, the steady
decode time is taken over all the turns (the spans in which every conversation of the load is
decoding one), the first-token time is the answer's, and the capacity load holds T // (chunk +
memory + problem room + memory turn) conversations, a conversation holding one turn at a time.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

from atom.eval import golong
from atom.eval.rows import fill_context_budget, prediction_entry

MEMORY_LINE = re.compile(r"ATOM MEMORY round (\d+): KV in use peak ([0-9.]+) GiB of ([0-9.]+) GiB reserved")
READS = re.compile(r"decode reads kept ([0-9.]+) dense ([0-9.]+) over (\d+) request steps")
DECODE_BATCH = re.compile(r"decode batch peak (\d+) requests")
DEFAULT_TOP_K = 20  # Qwen3's value, when the model ships no sampling config


def sampling_of(model: Path) -> dict:
    """Their temperature and top-p; top-k from the model's sampling config."""
    path = model / "generation_config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    shipped = bool(config.get("do_sample"))
    top_k = config.get("top_k") if shipped and config.get("top_k") is not None else DEFAULT_TOP_K
    return {"temperature": golong.TEMPERATURE, "top_p": golong.TOP_P, "top_k": int(top_k),
            "source": "generation_config.json" if shipped else "fallback (no do_sample in the model's generation config)"}


def engine_kwargs(arm: str, model: str, args, cuda: bool) -> dict:
    """sglang.Engine keywords: the workload alike for every arm (at most the largest task's items
    running at once, prefill chunk, memory fraction, seed, no prefix reuse across requests: a
    student's memory has none, no prefill CUDA graphs and no FlashInfer autotuning: the plugin
    runs neither; the batch size, the context and the decode CUDA graphs SGLang's own; a YaRN
    task's recipe and positions in the model's config), each
    engine otherwise at its fastest:
    stock SGLang's defaults for dense, the plugin's memory and fused decode for a student (as
    the RL sampler serves it)."""
    common = dict(max_running_requests=args.max_running, dtype="bfloat16", chunked_prefill_size=args.prefill_chunk,
                  mem_fraction_static=args.mem_fraction, random_seed=args.seed, log_level="error")
    if arm in ("dense", "memagent"):
        # a student this repo extracted names no SGLang model class in its config
        override = json.dumps({"architectures": ["Qwen3ForCausalLM"], **args.rope})
        return dict(model_path=model, json_model_override_args=override, disable_radix_cache=True,
                    disable_prefill_cuda_graph=True, disable_flashinfer_autotune=True, disable_cuda_graph=not cuda, **common)
    from sglang_atom import plugin

    rule = None
    if arm == "swa":
        rule = {"dms_window_size": args.swa_window - args.swa_sinks, "dms_baseline_sinks": args.swa_sinks}
    if arm == "snapkv":
        from sglang_atom.core import SINK_KEEP

        rule = {"dms_baseline_snapkv": args.snapkv_frac, "dms_initial_alpha_offset": SINK_KEEP}
    admission = {"dms_chunk_admission": True} if getattr(args, "chunk_admission", False) else {}
    return plugin.server_args(model, gate_only=arm in ("sw", "swa", "snapkv"), graphs=cuda, overlap=cuda, fused=True,
                              model_overrides={**(rule or {}), **args.rope, **admission}, **common)


def make_engine(arm: str, model: str, args):
    import sglang
    import torch

    from sglang_atom import plugin

    plugin.environment()
    plugin.install()  # the memory report on every arm (and the 'atom' backends for the students)
    return sglang.Engine(**engine_kwargs(arm, model, args, torch.cuda.is_available()))


async def run_requests(engine, prompts: list, budgets: list, sampling: dict, exact_length: bool = False) -> list:
    """Every prompt (token ids) streamed, all sent at once: per request the text, the finish reason,
    the prompt and completion tokens, its retractions, the first-token and end times. With
    exact_length a request ignores its end-of-sequence token (it generates its whole budget) and
    keeps its stream's arrivals: (time, tokens generated so far) per chunk."""
    params = {**{k: sampling[k] for k in ("temperature", "top_p", "top_k")}, "min_p": 0.0, "repetition_penalty": 1.0}
    if exact_length:
        params["ignore_eos"] = True

    async def one(ids, budget):
        began, first, last, arrivals = time.time(), None, None, []
        stream = await engine.async_generate(input_ids=ids, sampling_params={**params, "max_new_tokens": budget},
                                             stream=True)
        async for chunk in stream:
            if first is None and chunk.get("output_ids"):
                first = time.time()
            if exact_length and chunk.get("output_ids"):
                arrivals.append((time.time(), len(chunk["output_ids"])))
            last = chunk
        ended = time.time()
        meta = last["meta_info"]
        completion = int(meta["completion_tokens"])
        return {"text": last["text"], "output_ids": list(last["output_ids"]),
                "finish": (meta.get("finish_reason") or {}).get("type"),
                "prompt_tokens": len(ids), "completion_tokens": completion,
                "retractions": int(meta.get("num_retractions") or 0), "ttft_s": (first or ended) - began, "decode_ms_per_token":
                    1000 * (ended - (first or ended)) / max(completion - 1, 1), "seconds": ended - began,
                **({"arrivals": arrivals} if exact_length else {})}

    return await asyncio.gather(*(one(ids, budget) for ids, budget in zip(prompts, budgets)))


class Messages:
    """A tokenizer as golong's loaders use it, an item's rendered prompt replaced by its messages
    (the loaders' cuts applied): what a MemAgent conversation reads."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        if tokenize:  # a loader counting an item's tokens
            return self._tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)
        return json.dumps(messages)


async def run_conversations(engine, conversations: list, sampling: dict, exact_length: bool = False) -> list:
    """Every MemAgent conversation at once, a turn sent when the conversation's last one ends: per
    conversation one record in run_requests' form (the final turn's text, ids and finish; the times
    from the conversation's start) with its turns' counts. With exact_length every turn generates
    its whole budget (run_requests') and the record keeps each turn's arrivals (turn_arrivals)."""

    async def run(c):
        began, turns = time.time(), []
        while not c.done:
            text, budget = c.next_turn()
            started = time.time()
            (res,) = await run_requests(engine, [c.tokenizer.encode(text, add_special_tokens=False)], [budget], sampling,
                                        exact_length)
            assert res["finish"] in ("stop", "length"), res["finish"]
            c.take({"text": res["text"], "input_tokens": res["prompt_tokens"], "output_tokens": res["completion_tokens"],
                    "finish": res["finish"]})
            turns.append(res)
        final, sizes = turns[-1], [t["prompt_tokens"] + t["completion_tokens"] for t in turns]
        return {**final, "prompt_tokens": len(c.ids), "completion_tokens": sum(t["completion_tokens"] for t in turns),
                "answer_tokens": final["completion_tokens"], "turns": len(turns), "processed_tokens": sum(sizes),
                "live_tokens_peak": max(sizes), "memory_turns_capped": sum(t["finish"] == "length" for t in turns[:-1]),
                "retractions": sum(t["retractions"] for t in turns), "ttft_s": started + final["ttft_s"] - began,
                "seconds": time.time() - began, **({"turn_arrivals": [t["arrivals"] for t in turns]} if exact_length else {})}

    return await asyncio.gather(*(run(c) for c in conversations))


def memory_of(log: Path | None, offset: int, wait: float) -> dict:
    """The task's memory from the reports printed after ``offset`` in this process's log (the
    scheduler prints one per round, once idle; a task may span several): the peak over its
    rounds, the decode reads summed over them; read once no report has arrived for 3 s (or
    after ``wait``). {} without a log; a log without a report fails."""
    if log is None:
        return {}
    deadline, seen, settled = time.time() + wait, -1, 0.0
    while True:
        with open(log, "rb") as f:
            f.seek(offset)
            lines = [ln for ln in f.read().decode(errors="replace").splitlines() if MEMORY_LINE.search(ln)]
        if len(lines) != seen:
            seen, settled = len(lines), time.time()
        if (lines and time.time() - settled >= 3.0) or time.time() > deadline:
            break
        time.sleep(0.5)
    if not lines:
        raise SystemExit(f"no memory report in {log} after the task: the plugin's report (sglang_atom.plugin) is missing")
    mems = [MEMORY_LINE.search(ln) for ln in lines]
    out = {"kv_in_use_peak_gib": max(float(m.group(2)) for m in mems), "kv_reserved_gib": float(mems[-1].group(3)),
           "memory_rounds": len(lines)}
    batches = [int(b.group(1)) for b in (DECODE_BATCH.search(ln) for ln in lines) if b is not None]
    if batches:  # the scheduler's largest decode batch over the task's rounds
        out["decode_batch_peak"] = max(batches)
    reads = [r for r in (READS.search(ln) for ln in lines) if r is not None]
    if reads:  # a student's decode reads (the plugin's memory without read_once)
        kept, dense = sum(float(r.group(1)) for r in reads), sum(float(r.group(2)) for r in reads)
        out.update(reads_kept=kept, reads_dense=dense, read_steps=sum(int(r.group(3)) for r in reads),
                   compression_ratio_reads=round(dense / kept, 4))
    return out


def write_tokens(out: Path, results: list, meta: dict) -> None:
    """The generated ids beside the row (<row>.tokens.npz: ids, offsets,
    prompt_lengths, meta), in prediction order: each request's output ids, its stop token excluded."""
    import numpy as np

    ids = [r["output_ids"][:-1] if r["finish"] == "stop" else r["output_ids"] for r in results]
    lengths = [len(x) for x in ids]
    np.savez_compressed(str(out) + ".tokens.npz", ids=np.asarray([i for x in ids for i in x], dtype=np.int32),
                        offsets=np.cumsum([0] + lengths).astype(np.int64),
                        prompt_lengths=np.asarray([r["prompt_tokens"] for r in results], dtype=np.int64),
                        meta=json.dumps(meta))


def _p50(values):
    return round(statistics.median(values), 4) if values else None


def _mean(values):
    return round(statistics.fmean(values), 4) if values else None


def serving_prompts(tokenizer, counts: dict, as_messages: bool = False) -> dict:
    """length -> counts[length] distinct MRCR conversations longer than the length, each cut by the
    benchmark's own cut to about that many tokens (token ids, or with as_messages the cut
    conversation's messages), in the order of the benchmark's files (one pass: a conversation
    serves every length it is longer than and that still lacks prompts)."""
    prompts = {length: [] for length in counts}
    for name in ("mrcr/mrcr_0_128K.jsonl", "mrcr/mrcr_128K_512K.jsonl", "mrcr/mrcr_512K_1M.jsonl"):
        path = golong.data_root() / name
        if all(len(prompts[length]) >= counts[length] for length in counts):
            break
        if not path.exists():
            raise SystemExit(f"{path} missing (python -m atom.eval.golong --prepare {golong.data_root()})")
        with open(path) as f:
            for line in f:
                lacking = [length for length in counts if len(prompts[length]) < counts[length]]
                if not lacking:
                    return prompts
                messages = json.loads(line)["prompt"]
                messages = json.loads(messages) if isinstance(messages, str) else messages
                total = len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False))
                for length in lacking:
                    if total <= length + 1024:  # the cut leaves 1024 tokens of room: not longer than the length
                        continue
                    cut = golong.mrcr_truncate(messages, length + 1024, tokenizer)
                    ids = tokenizer(golong.render(tokenizer, cut)).input_ids
                    if len(ids) >= 0.98 * length:
                        prompts[length].append(cut if as_messages else ids)
    for length, ids in prompts.items():
        if len(ids) < counts[length]:
            raise SystemExit(f"{len(ids)} MRCR conversations longer than {length} tokens, {counts[length]} needed")
    return prompts


def steady_decode(results: list) -> dict:
    """The decode time per token while every request of a load decodes together: from the last
    request's first token to the first request's end, per request the time between its arrivals
    bounding that span over the tokens between them, and its median time between arrivals in the
    span. {} when the span is empty (the engine never held all the requests at once)."""
    start, end = max(r["arrivals"][0][0] for r in results), min(r["arrivals"][-1][0] for r in results)
    means, medians, steps = [], [], []
    for r in results:
        inside = [(t, k) for t, k in r["arrivals"] if start <= t <= end]
        if len(inside) < 2 or inside[-1][1] == inside[0][1]:
            return {}
        means.append(1000 * (inside[-1][0] - inside[0][0]) / (inside[-1][1] - inside[0][1]))
        medians.append(statistics.median(1000 * (b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(inside, inside[1:])))
        steps.append(inside[-1][1] - inside[0][1])
    return {"steady_ms_per_token_mean": _mean(means), "steady_ms_per_token_p50": _p50(medians), "steady_steps": min(steps)}


def steady_turns(results: list) -> dict:
    """steady_decode for conversations (records with turn_arrivals): the decode time per token over
    the spans in which every conversation of the load is decoding one of its turns, per
    conversation the time between its arrivals bounding each span over the tokens between them.
    {} when a conversation generates nothing inside the spans."""
    spans = None
    for r in results:
        own = [(a[0][0], a[-1][0]) for a in r["turn_arrivals"] if a]
        if spans is None:
            spans = own
            continue
        both, i, j = [], 0, 0
        while i < len(spans) and j < len(own):  # the two sorted lists' common spans
            start, end = max(spans[i][0], own[j][0]), min(spans[i][1], own[j][1])
            if start < end:
                both.append((start, end))
            i, j = (i + 1, j) if spans[i][1] < own[j][1] else (i, j + 1)
        spans = both
    means, steps = [], []
    for r in results:
        seconds = tokens = 0
        for start, end in spans:
            for arrivals in r["turn_arrivals"]:
                inside = [(t, k) for t, k in arrivals if start <= t <= end]
                if len(inside) >= 2:
                    seconds, tokens = seconds + inside[-1][0] - inside[0][0], tokens + inside[-1][1] - inside[0][1]
        if not tokens:
            return {}
        means.append(1000 * seconds / tokens)
        steps.append(tokens)
    return {"steady_ms_per_token_mean": _mean(means), "steady_steps": min(steps)}


def serve_sweep(args, engine, prompts: dict, sampling: dict, rows: dict, log: Path | None, conversation=None) -> None:
    """One row per length of ``rows`` (length -> its file): the loads of the length in turn, each
    with its requests' times and the memory report of its round. With ``conversation`` (index,
    messages -> a MemAgent conversation) a request is a conversation: every turn generates its
    whole budget, the steady decode time is taken over all its turns (steady_turns)."""
    for length, out in rows.items():
        loads = []
        for i, n in enumerate([2] + args.loads[length]):  # the first load is not recorded
            offset = log.stat().st_size if log is not None and log.exists() else 0
            began = time.time()
            if conversation is None:
                run = run_requests(engine, prompts[length][:n], [args.max_new_tokens] * n, sampling, exact_length=True)
            else:
                run = run_conversations(engine, [conversation(j, m) for j, m in enumerate(prompts[length][:n])], sampling,
                                        exact_length=True)
            results = engine.loop.run_until_complete(run)
            wall = time.time() - began
            finishes = sorted({r["finish"] for r in results})
            assert finishes == ["length"], f"length {length}, {n} requests: ended {finishes}"
            memory = memory_of(log, offset, args.memory_wait)
            if i == 0:
                continue
            loads.append({
                "in_flight": n, "capacity_probe": n not in args.in_flight, "wall_seconds": round(wall, 1),
                "prompt_tokens_mean": _mean([float(r["prompt_tokens"]) for r in results]),
                "retracted": sum(r["retractions"] > 0 for r in results),
                **(steady_decode(results) if conversation is None else steady_turns(results)),
                "ttft_s_p50": _p50([r["ttft_s"] for r in results]), "ttft_s_mean": _mean([r["ttft_s"] for r in results]),
                "decode_ms_per_token_p50": _p50([r["decode_ms_per_token"] for r in results]),
                "output_tokens_per_second": round(sum(r["completion_tokens"] for r in results) / max(wall, 1e-9), 2),
                **memory,
                "requests": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                              if k not in ("text", "output_ids", "arrivals", "turn_arrivals")} for r in results]})
            print(f"GOLONG SGLANG LOAD length {length} in flight {n}: steady decode {loads[-1].get('steady_ms_per_token_mean')} "
                  f"ms/token, first token {loads[-1]['ttft_s_p50']} s p50, {memory.get('decode_batch_peak')} in a decode "
                  f"batch at most, KV in use {memory.get('kv_in_use_peak_gib')} GiB, {wall:.0f} s", flush=True)
        overall = {"model_path": args.model, "engine": "sglang", "arm": args.arm, "task": "serving_mrcr", "length": length, "horizon": args.horizon,
                   "hostname": platform.node(), "max_running": args.max_running, "max_new_tokens": args.max_new_tokens,
                   "sampling": sampling, "prefill_chunk": args.prefill_chunk, "mem_fraction": args.mem_fraction, "chunk_admission": args.chunk_admission,
                   **getattr(args, "row_extra", {})}
        tmp = out.with_name(out.name + ".partial")
        tmp.write_text(json.dumps({"overall": overall, "loads": loads}))
        os.replace(tmp, out)
        print(f"GOLONG SGLANG ROW {out.name}: {len(loads)} loads", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model directory")
    parser.add_argument("--name", required=True, help="the rows' model name")
    parser.add_argument("--arm", required=True, choices=("dense", "mw", "sw", "swa", "snapkv", "memagent"))
    parser.add_argument("--config", default=None, help="--arm memagent: the arm's RL config (its memagent block)")
    parser.add_argument("--swa-window", type=int, default=None, help="--arm swa: W, the tokens each query reads")
    parser.add_argument("--snapkv-frac", type=float, default=None, help="--arm snapkv: the share of each prompt kept")
    parser.add_argument("--swa-sinks", type=int, default=4, help="--arm swa: s, the first positions kept")
    parser.add_argument("--tasks", nargs="+", default=[])
    parser.add_argument("--serving-lengths", type=int, nargs="+", default=[], help="the serving sweep's prompt lengths (tokens), in place of --tasks")
    parser.add_argument("--in-flight", type=int, nargs="+", default=[1, 8, 32], help="the serving sweep's loads: requests sent at once")
    parser.add_argument("--capacity-tokens", type=int, default=0, help="the serving sweep's capacity load: this many prompt tokens' requests (0: none)")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="the first N items of each task (0: all)")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0: the protocol's budget")
    parser.add_argument("--mem-fraction", type=float, default=0.85)
    parser.add_argument("--prefill-chunk", type=int, default=8192, help="SGLang's chunked prefill size")
    parser.add_argument("--chunk-admission", action="store_true",
                        help="a student: a prompt longer than a prefill chunk admitted by chunk (sglang_atom.allocator)")
    parser.add_argument("--log", default=None, help="the file this process's stdout goes to (the memory report)")
    parser.add_argument("--memory-wait", type=float, default=30.0)
    args = parser.parse_args(argv)
    assert (args.arm == "swa") == (args.swa_window is not None), "--swa-window goes with --arm swa"
    assert (args.arm == "snapkv") == (args.snapkv_frac is not None), "--snapkv-frac goes with --arm snapkv"
    assert args.arm != "swa" or args.swa_window > args.swa_sinks >= 0, (args.swa_window, args.swa_sinks)
    memagent = args.arm == "memagent"
    assert memagent == (args.config is not None), "--config goes with --arm memagent"
    assert bool(args.tasks) != bool(args.serving_lengths), "--tasks or --serving-lengths"
    assert not args.chunk_admission or args.arm in ("mw", "sw"), "--chunk-admission: the plugin's memory (mw or sw)"
    if args.serving_lengths:
        return _serving_main(args)
    for task in args.tasks:
        assert golong.is_golong_task(task), f"{task} is not a golong_* task"
        assert golong.SPECS[task][1] == golong.SPECS[args.tasks[0]][1], "one engine: its tasks share one RoPE recipe"
    args.horizon = max(golong.SPECS[t][0] for t in args.tasks)
    recipe = golong.SPECS[args.tasks[0]][1]  # YaRN past the native positions: SGLang merges it into the model's rope_parameters
    args.rope = {"rope_parameters": recipe, "max_position_embeddings": args.horizon} if recipe else {}
    from transformers import AutoTokenizer

    model = Path(args.model)
    if args.arm in ("swa", "snapkv"):  # the fixed-policy start (its gate closes every key), never a trained student
        offset = json.loads((model / "config.json").read_text()).get("dms_initial_alpha_offset")
        assert offset is not None and offset <= -100, f"--arm {args.arm} needs the fixed-policy start, not {model} (offset {offset})"
    tokenizer = AutoTokenizer.from_pretrained(str(model))
    sampling = sampling_of(model)
    variant = args.arm if args.arm in ("dense", "memagent") else "evict"
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in args.tasks if not (out_dir / f"{args.name}.{t}.{variant}.seed{args.seed}.json").exists()]
    if not todo:
        print("GOLONG SGLANG nothing to do: every row exists", flush=True)
        return 0
    log = Path(args.log) if args.log else None
    loaded = {}
    for task in todo:
        items, scorer, defaults = golong.load_golong_task(task, Messages(tokenizer) if memagent else tokenizer)
        loaded[task] = (items[:args.limit] if args.limit else items, scorer, defaults)
    args.max_running = max(len(items) for items, _, _ in loaded.values())
    if memagent:
        import yaml

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import rl_memagent as ma

        cfg = yaml.safe_load(Path(args.config).read_text())
        turn = ma.settings(cfg, cfg["rl"])
    engine = make_engine(args.arm, str(model), args)
    try:
        for task in todo:
            out = out_dir / f"{args.name}.{task}.{variant}.seed{args.seed}.json"
            items, scorer, defaults = loaded[task]
            horizon = golong.SPECS[task][0]
            budget = args.max_new_tokens or defaults["max_new_tokens"]
            if memagent:
                turn.final_max_tokens = budget
                # a source without "math": no item is a boxed-answer row of the arm's pool
                run = run_conversations(engine, [ma.probe.Conversation(
                    i, {"messages": json.loads(item["text"]), "source": "golong"}, tokenizer, turn,
                    dict(cfg["rl"]["chat_template_kwargs"])) for i, item in enumerate(items)], sampling)
            else:
                prompts = [tokenizer(item["text"]).input_ids for item in items]
                budgets = [fill_context_budget(budget, horizon, len(ids)) for ids in prompts]
                run = run_requests(engine, prompts, budgets, sampling)
            offset = log.stat().st_size if log is not None and log.exists() else 0
            print(f"=== {args.name} / {task} / {variant} / seed {args.seed}: {len(items)} items", flush=True)
            began = time.time()
            # the engine's own loop, where its tokenizer manager runs (as scripts/rl_sglang.py drives it)
            results = engine.loop.run_until_complete(run)
            wall = time.time() - began
            finishes = [r["finish"] for r in results]
            assert all(f in ("stop", "length") for f in finishes), f"{task}: requests ended {sorted(set(finishes))}"
            retracted = sum(r["retractions"] > 0 for r in results)
            assert not (retracted and args.arm == "snapkv"), f"{task}: {retracted} SnapKV requests retracted (re-prefilled)"
            memory = memory_of(log, offset, args.memory_wait)
            predictions = []
            for item, res in zip(items, results):
                predictions.append(prediction_entry(item["gold"], res["text"], scorer(res["text"], item["gold"]),
                                                    keep_response=defaults["judged"]))
                predictions[-1].update(item.get("meta", {}))
            requests = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                         if k not in ("text", "output_ids")} for r in results]
            overall = {
                "model_path": str(model), "engine": "sglang", "arm": args.arm, "mode": f"sglang {variant}", "task": task,
                "hostname": platform.node(), "max_running": args.max_running, "retracted": retracted, "max_new_tokens": budget,
                "fill_context": not memagent, "horizon": horizon, "samples": len(predictions),
                "golong": {**defaults, **golong.aggregate(task, predictions)}, "sampling": sampling,
                "accuracy": round(sum(p["score"] for p in predictions) / len(predictions), 4) if predictions else None,
                "capped_frac": round(sum(r["finish"] == "length" for r in results) / max(len(results), 1), 4),
                "ttft_s_p50": _p50([r["ttft_s"] for r in results]), "ttft_s_mean": _mean([r["ttft_s"] for r in results]),
                "decode_ms_per_token_p50": _p50([r["decode_ms_per_token"] for r in results]),
                "decode_ms_per_token_mean": _mean([r["decode_ms_per_token"] for r in results]),
                "wall_seconds": round(wall, 1),
                "output_tokens_per_second": round(sum(r["completion_tokens"] for r in results) / max(wall, 1e-9), 2),
                "prefill_chunk": args.prefill_chunk, "mem_fraction": args.mem_fraction, "chunk_admission": args.chunk_admission, **memory,
                **({"baseline": "swa", "baseline_window": args.swa_window, "baseline_sinks": args.swa_sinks}
                   if args.arm == "swa" else {}),
                **({"baseline": "snapkv", "baseline_frac": args.snapkv_frac} if args.arm == "snapkv" else {}),
                **({"memagent": {k: getattr(turn, k) for k in ("chunk", "memory", "problem", "turn_max_tokens", "memory_thinking")}}
                   if memagent else {}),
            }
            write_tokens(out, results, {"model_path": str(model), "task": task, "seed": args.seed,
                                        "engine": "sglang"})
            tmp = out.with_name(out.name + ".partial")
            tmp.write_text(json.dumps({"overall": overall, "requests": requests, "predictions": predictions}))
            os.replace(tmp, out)
            print(f"GOLONG SGLANG ROW {out.name}: accuracy {overall['accuracy']}, capped {overall['capped_frac']}, "
                  f"{memory.get('decode_batch_peak')} in a decode batch at most, decode {overall['decode_ms_per_token_p50']} "
                  f"ms/token p50, first token {overall['ttft_s_p50']} s p50, {wall:.0f} s", flush=True)
    finally:
        engine.shutdown()
    print(f"GOLONG SGLANG DONE {args.name} {variant} seed {args.seed}", flush=True)
    return 0


def _serving_main(args) -> int:
    assert args.arm in ("dense", "mw", "sw", "memagent"), "the serving sweep serves dense, a student or MemAgent"
    assert args.max_new_tokens > 0, "the serving sweep needs --max-new-tokens: every request generates exactly that many"
    from transformers import AutoTokenizer

    model = Path(args.model)
    positions = json.loads((model / "config.json").read_text())["max_position_embeddings"]
    variant = args.arm if args.arm in ("dense", "memagent") else "evict"
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {n: out_dir / f"{args.name}.serving_mrcr_{n}.{variant}.seed{args.seed}.json" for n in args.serving_lengths}
    rows = {n: out for n, out in rows.items() if not out.exists()}
    if not rows:
        print("GOLONG SGLANG nothing to do: every row exists", flush=True)
        return 0
    horizon, recipe = positions, None  # the model's own positions
    reach = max(rows) + 1024 + args.max_new_tokens  # a prompt's cut leaves 1024 tokens of room
    turn = None
    if args.arm == "memagent":  # a turn is the request: at the model's own positions at every length
        import yaml

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import rl_memagent as ma

        cfg = yaml.safe_load(Path(args.config).read_text())
        turn = ma.settings(cfg, cfg["rl"])
        turn.final_max_tokens = args.max_new_tokens
        assert turn.max_model_len <= positions, (turn.max_model_len, positions)
        held = turn.chunk + turn.memory + turn.problem + turn.turn_max_tokens  # what a conversation holds at once
        args.row_extra = {"memagent": {k: getattr(turn, k) for k in ("chunk", "memory", "problem", "turn_max_tokens", "memory_thinking")}}
    elif reach > positions:  # past them: the YaRN recipe of the shortest MRCR task that reaches
        tasks = [golong.SPECS[t] for t in ("golong_mrcr_128k_512k", "golong_mrcr_512k_1m") if golong.SPECS[t][0] >= reach]
        assert tasks, f"lengths up to {max(rows)}: no MRCR task's positions reach {reach} tokens"
        horizon, recipe = tasks[0][:2]
    args.horizon = horizon
    args.rope = {"rope_parameters": recipe, "max_position_embeddings": horizon} if recipe else {}
    capacity = {n: args.capacity_tokens // (n if turn is None else min(n, held)) for n in rows}
    args.loads = {n: sorted(set(args.in_flight) | ({capacity[n]} if capacity[n] > max(args.in_flight) else set())) for n in rows}
    args.max_running = max(max(loads) for loads in args.loads.values())
    tokenizer = AutoTokenizer.from_pretrained(str(model))
    prompts = serving_prompts(tokenizer, {n: max(2, *args.loads[n]) for n in rows}, as_messages=turn is not None)
    conversation = None
    if turn is not None:
        def conversation(i, messages):
            return ma.probe.Conversation(i, {"messages": messages, "source": "golong"}, tokenizer, turn,
                                         dict(cfg["rl"]["chat_template_kwargs"]))
    for n, ids in prompts.items():
        if turn is None:
            longest = max(len(x) for x in ids)
            assert longest + args.max_new_tokens <= horizon, f"length {n}: {longest} + {args.max_new_tokens} tokens over the {horizon} positions"
            sizes = f"prompts of {min(len(x) for x in ids)} to {longest} tokens"
        else:
            sizes = f"{len(ids)} conversations read in chunks of {turn.chunk} tokens"
        print(f"=== {args.name} / serving_mrcr {n} / {variant} / seed {args.seed}: loads {args.loads[n]}, {sizes}", flush=True)
    engine = make_engine(args.arm, str(model), args)
    try:
        serve_sweep(args, engine, prompts, sampling_of(model), rows, Path(args.log) if args.log else None, conversation)
    finally:
        engine.shutdown()
    print(f"GOLONG SGLANG DONE {args.name} {variant} seed {args.seed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
