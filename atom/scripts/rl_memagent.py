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
"""MemAgent as an arm of the extend stage's RL loop (arXiv 2507.02259): the stages that differ from
scripts/rl_rollout.py's, on the same iteration directory, pool cursor, rewards, group selection and
advantages.

A sample of a prompt is one MemAgent conversation (scripts/memagent_decode_probe.py: the context
read in chunks, each turn rewriting a text memory, a final turn answering from the problem and the
memory). Its reward is the final answer's; every turn of it is a training row of its own (the turn's
prompt, then the tokens it sampled, with the sampler's log-probabilities) carrying the conversation's
advantage, as in the paper's multi-conversation objective.

Stages (the config's ``memagent`` block: chunk, memory, problem, turn_max_tokens, memory_thinking,
max_model_len, mem_fraction):
  sample  (the SGLang image, one process per GPU; the arms' engine, a model without compression on
          SGLang's own memory, its prefix cache sharing what a prompt's conversations have in
          common) the iteration streamed as rl_sglang.py streams the arms': the processes claim
          the prompts in pool order from --cursor, rl.sglang_prompts_in_flight at a time and
          rl.samples_per_prompt conversations each, and write a prompt's record as its
          conversations end -> samples-r<r>-s<shard>-<launch>.jsonl (the final turn in rl_rollout's
          sample format, and under "turns" every turn's text, tokens, log-probabilities and prompt
          length), then its GoLongRL rewards -> rewards-<launch>-s<shard>.jsonl; the prompts past
          the selection (the first rl.groups informative groups) are aborted or never started
  build   (training container, CPU) rl_rollout's build on the final answers (GoLongRL's rewards,
          the first rl.groups informative groups in pool order, GRPO advantages; exit 3 on a
          shortfall), then the selected conversations' turns as rows.jsonl and targets/: each turn's
          prompt rebuilt from the pool row and the turns before it and checked against the sampled
          prompt's length. Rows with the same tokens (a prompt's samples that wrote the same first
          memory) stay separate rows and share the mean of their advantages, the targets being keyed
          by a row's tokens. The rows are written a group at a time: one turn of one prompt, its
          rl.samples_per_prompt conversations' rows, which share the turn's prompt up to their
          memories (the trainer's micro-batch). With --multiple, the groups beyond a multiple of it
          leave (the last memory turns in file order): whole micro-batches on every rank.
  config  the iteration's training config: one optimizer step over the rows, a micro-batch per
          turn group (chunked_training.shared_prompt_groups rows under shared_prompt_prefix).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memagent_decode_probe as probe  # noqa: E402
import rl_rollout as rr  # noqa: E402

TEMPLATE_ROOM = 512  # the turn template and the chat template around a turn's fields


def settings(cfg: dict, rl: dict) -> SimpleNamespace:
    """The memagent block as the probe's conversations and engine read it."""
    m = cfg["memagent"]
    s = SimpleNamespace(chunk=int(m["chunk"]), memory=int(m["memory"]), problem=int(m.get("problem", 1024)),
                        turn_max_tokens=int(m["turn_max_tokens"]), final_max_tokens=int(rl["max_tokens"]),
                        memory_thinking=m["memory_thinking"], max_model_len=int(m["max_model_len"]),
                        mem_fraction=float(m["mem_fraction"]))
    assert s.memory_thinking in ("on", "off"), s.memory_thinking
    longest = s.problem + s.memory + TEMPLATE_ROOM + max(s.chunk + s.turn_max_tokens, s.final_max_tokens)
    assert longest <= s.max_model_len, ("a turn's prompt and output must fit memagent.max_model_len", longest, s.max_model_len)
    return s


class Turns(probe.Conversation):
    """A conversation that sends its turns as token ids and keeps what each one sampled."""

    def __init__(self, *args, eos: set):
        super().__init__(*args)
        self.eos, self.records = eos, []

    def next_ids(self) -> tuple[list, int]:
        text, budget = self.next_turn()
        return self.tokenizer.encode(text, add_special_tokens=False), budget

    def take(self, out: dict) -> None:
        ids, logp = out["completion_ids"], out["logprobs"]
        assert len(ids) == len(logp) == out["output_tokens"], (len(ids), len(logp), out["output_tokens"])
        # a turn that stopped by itself ends in its stop token, a target of its row like any other
        assert out["finish"] in ("stop", "length"), out["finish"]
        assert out["finish"] != "stop" or (ids and ids[-1] in self.eos), ("a stopped turn without its stop token", ids[-3:])
        self.records.append({"text": out["text"], "completion_ids": ids, "logprobs": logp, "finish_reason": out["finish"],
                             "prompt_tokens": out["input_tokens"]})
        super().take(out)

    def sample(self) -> dict:
        final = self.records[-1]
        return {"completion_ids": final["completion_ids"], "logprobs": final["logprobs"],
                "finish_reason": final["finish_reason"], "text": final["text"], "turns": self.records}


class SglangEngine:
    """SGLang serving the policy's export without compression (the dense arm's backend, a turn a
    request): one sampled turn with its tokens' log-probabilities."""

    def __init__(self, base: Path, m: SimpleNamespace, rl: dict, seed: int, eos: set, decode):
        import sglang
        import torch

        from sglang_atom import plugin

        plugin.environment()
        plugin.install()
        cuda = torch.cuda.is_available()
        running = rl["sglang_prompts_in_flight"] * rl["samples_per_prompt"]  # every conversation of the prompts in flight
        self.engine = sglang.Engine(**plugin.dense_server_args(
            str(base), max_running_requests=running, context_length=m.max_model_len, dtype="bfloat16",
            chunked_prefill_size=rl["sampler_prefill_chunk"], random_seed=seed, log_level="error", graphs=cuda, overlap=cuda,
            mem_fraction_static=m.mem_fraction, **({"cuda_graph_max_bs_decode": running} if cuda else {})))
        self.params = dict(n=1, temperature=rl["temperature"], top_p=rl["top_p"], top_k=-1, min_p=0.0, stop_token_ids=sorted(eos))
        self.decode = decode

    def run(self, coroutine):
        return self.engine.loop.run_until_complete(coroutine)

    async def one(self, ids: list, budget: int) -> dict:
        o = await self.engine.async_generate(input_ids=ids, sampling_params={**self.params, "max_new_tokens": budget},
                                             return_logprob=True)
        tokens = list(o["output_ids"])
        return {"text": self.decode(tokens, skip_special_tokens=True), "output_tokens": len(tokens), "input_tokens": len(ids),
                "finish": (o["meta_info"]["finish_reason"] or {}).get("type"), "completion_ids": tokens,
                "logprobs": [float(x[0]) for x in o["meta_info"]["output_token_logprobs"]]}

    def close(self) -> None:
        self.engine.shutdown()


def make_engine(base: Path, m: SimpleNamespace, rl: dict, seed: int, eos: set, decode):
    return SglangEngine(base, m, rl, seed, eos, decode)


def _tokenizer(cfg: dict, rl: dict):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer_name") or rl["base_model"])


def sample_main(args, cfg: dict, rl: dict) -> None:
    import rl_sglang

    began = time.time()
    rr.check_pool_meta(rl)
    m, pool, iter_dir = settings(cfg, rl), rr.LazyJsonl(rl["pool"]), Path(args.iter_dir)
    iter_dir.mkdir(parents=True, exist_ok=True)
    cursor, n, per_round = args.cursor, rl["samples_per_prompt"], rl["prompts_per_round"]
    limit = cursor + rl["max_rounds"] * per_round
    launch = args.launch or str(os.getpid())
    done = rl_sglang.sampled_indices(iter_dir)
    print(f"MEMAGENT SAMPLE iteration dir {iter_dir} from cursor {cursor} shard {args.shard}: {len(done)} prompts done, "
          f"model {args.model}, chunk {m.chunk}, memory {m.memory}, turn budget {m.turn_max_tokens}, memory thinking "
          f"{m.memory_thinking}, {rl['sglang_prompts_in_flight']} prompts in flight", flush=True)
    tokenizer = _tokenizer(cfg, rl)
    eos = set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    kwargs = dict(rl["chat_template_kwargs"])
    # a different stream in every process of every iteration
    seed = (rl["seed"] * 1_000_003 + cursor * args.num_shards + args.shard) % (2 ** 31)
    engine = make_engine(Path(args.model) / "base", m, rl, seed, eos, tokenizer.decode)
    stats, spans = Counter(), {}

    async def converse(c):
        while not c.done:
            ids, budget = c.next_ids()
            c.take(await engine.one(ids, budget))

    async def one(i):
        p, started = rr.pool_prompt(pool, i, rl["seed"], per_round), time.time()
        conversations = [Turns(i, p, tokenizer, m, kwargs, eos=eos) for _ in range(n)]
        await asyncio.gather(*(converse(c) for c in conversations))
        return p, [c.sample() for c in conversations], started

    def reward(out, record: dict) -> None:
        scored = [rr.golongrl_reward(smp, record) for smp in record["samples"]]
        out.write(json.dumps({"index": record["index"], "rewards": [v for v, _ in scored],
                              "reasons": [why for _, why in scored]}) + "\n")
        out.flush()

    async def stream():
        # rl_sglang.stream's loop on conversations: the prompts claimed in pool order, the bound read
        # from the rewards of every process, a prompt past it aborted
        claims = rl_sglang.Claims(iter_dir / "claims", cursor, done)
        in_flight, files = {}, {}
        bound, read_at = limit, 0.0
        with open(iter_dir / f"rewards-{launch}-s{args.shard}.jsonl", "a") as rewards:
            # a prompt whose record a killed start wrote without its rewards
            rewarded = set(rr.read_streamed(iter_dir, "rewards-*.jsonl")) if done else set()
            for i, record in (rr.read_streamed(iter_dir, "samples-r*-s*.jsonl") if done - rewarded else {}).items():
                if i not in rewarded:
                    reward(rewards, record)
            try:
                while True:
                    if time.time() - read_at >= rl_sglang.POLL:
                        verdicts = {i: rr.informative_group(v["rewards"])
                                    for i, v in rr.read_streamed(iter_dir, "rewards-*.jsonl").items()}
                        bound, read_at = rr.stream_selection(verdicts, cursor, rl["groups"], limit)[1], time.time()
                    for i, task in in_flight.items():
                        if i >= bound and not task.done():
                            task.cancel()
                    while len(in_flight) < rl["sglang_prompts_in_flight"] and (i := claims.take(bound)) is not None:
                        in_flight[i] = asyncio.create_task(one(i))
                    if not in_flight:
                        break
                    await asyncio.wait(in_flight.values(), timeout=rl_sglang.POLL, return_when=asyncio.FIRST_COMPLETED)
                    for i in [i for i, task in in_flight.items() if task.done()]:
                        task = in_flight.pop(i)
                        if task.cancelled():
                            stats["aborted"] += 1
                            print(f"MEMAGENT SAMPLE prompt {i} aborted: past the selection's bound {bound}", flush=True)
                            continue
                        p, samples, started = task.result()
                        rnd = (i - cursor) // per_round
                        if rnd not in files:
                            files[rnd] = open(iter_dir / f"samples-r{rnd}-s{args.shard}-{launch}.jsonl", "a")
                        line = rr._sample_record(i, p, [], samples)
                        files[rnd].write(line)
                        files[rnd].flush()
                        reward(rewards, json.loads(line))
                        span = spans.setdefault(rnd, [started, time.time(), 0])
                        span[0], span[1], span[2] = min(span[0], started), time.time(), span[2] + 1
                        stats.update(prompts=1, turns=sum(len(s["turns"]) for s in samples),
                                     tokens=sum(len(t["completion_ids"]) for s in samples for t in s["turns"]))
                        read_at = 0.0  # its rewards count at once
            finally:
                for f in files.values():
                    f.close()
                for task in in_flight.values():
                    task.cancel()

    try:
        engine.run(stream())
    finally:
        engine.close()
    for rnd, (first, last, count) in spans.items():
        (iter_dir / f"time-r{rnd}-s{args.shard}.json").write_text(json.dumps({"seconds": last - first, "prompts": count}))
    seconds = time.time() - began
    print(f"MEMAGENT SAMPLE DONE shard {args.shard}: {dict(stats)} in {seconds:.0f} s "
          f"({stats['tokens'] / max(seconds, 1e-9):.0f} tok/s)", flush=True)


def build_main(args, cfg: dict, rl: dict) -> int:
    from atom import rollout_targets as rt

    iter_dir = Path(args.iter_dir)
    # the selection on the final answers: rl_rollout's own rewards, group filter, advantages and statistics
    # (--multiple is this stage's, on the rows)
    code = rr.build_main(argparse.Namespace(**{**vars(args), "multiple": 1}), rl)
    if code:
        return code
    selected = {row["id"]: row for row in rr._read_jsonl(iter_dir / "rows.jsonl")}
    m, pool, tokenizer = settings(cfg, rl), rr.LazyJsonl(rl["pool"]), _tokenizer(cfg, rl)
    kwargs = dict(rl["chat_template_kwargs"])
    groups, memory_turns = [], []  # a group: one turn of one prompt, its conversations' rows in sample order
    records = rr.read_streamed(iter_dir, "samples-r*-s*.jsonl")
    for index in sorted(records):
        r = records[index]
        if f"{r['id']}#0" not in selected:
            continue
        counts = {len(smp["turns"]) for smp in r["samples"]}
        assert len(counts) == 1, ("the conversations of a prompt read the same chunks", r["id"], counts)
        turns = [[] for _ in range(counts.pop())]
        for j, smp in enumerate(r["samples"]):
            chosen = selected[f"{r['id']}#{j}"]
            # the conversation again from the pool row: each turn's prompt as the sampler rendered it
            c = probe.Conversation(index, rr.pool_prompt(pool, index, rl["seed"], rl["prompts_per_round"]), tokenizer, m, kwargs)
            for t, turn in enumerate(smp["turns"]):
                text, _ = c.next_turn()
                prompt = tokenizer.encode(text, add_special_tokens=False)
                assert len(prompt) == turn["prompt_tokens"], ("a rebuilt prompt differs from the sampled one", r["id"], j, t,
                                                               len(prompt), turn["prompt_tokens"])
                ids = prompt + turn["completion_ids"]
                assert len(ids) <= m.max_model_len, len(ids)
                turns[t].append(({"id": f"{r['id']}#{j}@{t}", "source": r["source"], "token_ids": ids, "completion_start": len(prompt),
                                  "reward": chosen["reward"], "advantage": chosen["advantage"]}, turn["logprobs"]))
                c.take({"text": turn["text"], "output_tokens": len(turn["completion_ids"]), "input_tokens": len(prompt),
                        "finish": turn["finish_reason"]})
            assert c.done, (r["id"], j)
            memory_turns.append(len(smp["turns"]) - 1)
        groups.extend(turns)
    multiple = max(int(args.multiple or 1), 1)
    if len(groups) % multiple:
        # whole micro-batches on every rank: the last memory turns in file order leave (a final turn never)
        dropped = len(groups) % multiple
        memory = [g for g, group in enumerate(groups) if (g + 1 < len(groups) and group[0][0]["id"].split("#")[0]
                                                           == groups[g + 1][0][0]["id"].split("#")[0])]
        assert dropped <= len(memory), ("fewer memory turns than the groups to drop", dropped, len(memory))
        print(f"MULTIPLE {len(groups)} turn groups -> {len(groups) - dropped} (a multiple of {multiple}): the last "
              f"{dropped} memory turns dropped")
        for g in reversed(memory[-dropped:]):
            del groups[g]
    rows = [row for group in groups for row in group]
    # the targets are keyed by a row's tokens: rows with the same tokens share the mean of their advantages
    same = defaultdict(list)
    for row, _ in rows:
        same[rt.row_key(row["token_ids"])].append(row["advantage"])
    targets = iter_dir / "targets"
    shutil.rmtree(targets, ignore_errors=True)
    written = set()
    for row, logp in rows:
        key = rt.row_key(row["token_ids"])
        row["advantage"] = float(np.mean(same[key]))
        if key not in written:
            written.add(key)
            rt.write_row(targets, key, np.arange(row["completion_start"], len(row["token_ids"])), np.asarray(logp), row["advantage"])
    rr._write_jsonl_atomic([row for row, _ in rows], iter_dir / "rows.jsonl")
    stats = json.loads((iter_dir / "stats.json").read_text())
    tokens = [len(row["token_ids"]) for row, _ in rows]
    stats.update(rows=len(rows), memagent={
        "groups": len(groups), "conversations": len(memory_turns), "memory_turns_mean": float(np.mean(memory_turns)),
        "rows_same_tokens": len(rows) - len(written), "row_tokens_mean": float(np.mean(tokens)), "row_tokens_max": max(tokens),
        "trained_tokens": int(sum(len(row["token_ids"]) - row["completion_start"] for row, _ in rows))})
    (iter_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"MEMAGENT BUILD DONE rows={len(rows)} groups={len(groups)} conversations={len(memory_turns)} memory turns per conversation="
          f"{np.mean(memory_turns):.1f} rows with the same tokens={len(rows) - len(written)} row tokens mean/max="
          f"{np.mean(tokens):.0f}/{max(tokens)}")
    return 0


def config_main(args, cfg: dict, rl: dict) -> None:
    iter_dir, n = Path(args.iter_dir), rl["samples_per_prompt"]
    rows = sum(1 for _ in open(iter_dir / "rows.jsonl"))
    ct, hf = cfg["chunked_training"], cfg["hf_trainer"]
    assert ct.get("shared_prompt_groups") == n and ct.get("shared_prompt_prefix") and hf["per_device_train_batch_size"] == n, (
        "a micro-batch is a turn group: shared_prompt_groups = per-device batch = rl.samples_per_prompt, shared_prompt_prefix")
    groups = rows // n
    assert rows == groups * n and groups % args.gpus == 0, ("whole turn groups on every rank", rows, n, args.gpus)
    out = json.loads(json.dumps(cfg))
    out["data"].update(blend="RolloutRows:1.0", rollout_rows=str(iter_dir / "rows.jsonl"),
                       rollout_targets=str(iter_dir / "targets"), train_samples=rows)
    out["hf_trainer"].update(max_steps=args.iteration + 1, save_steps=1, gradient_accumulation_steps=groups // args.gpus,
                             resume_from_checkpoint="auto", ignore_data_skip=True)
    if args.output_dir:
        out["hf_trainer"]["output_dir"] = args.output_dir
    if args.iteration > 0:
        # exactly the previous iteration's checkpoint
        out["hf_trainer"]["resume_from_checkpoint"] = str(Path(out["hf_trainer"]["output_dir"]) / f"checkpoint-{args.iteration}")
    if args.wandb:
        out["hf_trainer"]["report_to"] = ["wandb"]
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"MEMAGENT CONFIG iteration {args.iteration}: {rows} rows in {groups} turn groups, one step, accum "
          f"{groups // args.gpus} x {n} rows on {args.gpus} GPUs -> {args.out}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--model", required=True, help="the policy's export (scripts/rl_rollout.py export): its base directory is served")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--launch", default=None, help="this start's name in the streamed files")
    p = sub.add_parser("build")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--wandb-step", type=int, default=None)
    p.add_argument("--multiple", type=int, default=1, help="keep a multiple of this many turn groups (the GPUs)")
    p = sub.add_parser("config")
    p.add_argument("--iter-dir", required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--wandb", action="store_true")
    for p in sub.choices.values():
        p.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    rl = rr.rl_settings(cfg)
    if args.stage == "sample":
        sample_main(args, cfg, rl)
    elif args.stage == "config":
        config_main(args, cfg, rl)
    else:
        return build_main(args, cfg, rl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
