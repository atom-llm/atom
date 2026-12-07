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
"""The policy-gradient loop's SGLang sampler (rl.sampler sglang, the SGLang image):
one engine per GPU, an iteration's prompts streamed in pool order.

Each process claims the next prompt in pool order no process holds (an exclusive
file under <iter dir>/claims) while it has fewer than rl.sglang_prompts_in_flight
in flight, and samples each as one generate of n = rl.samples_per_prompt: SGLang's
warm-up stores the prompt once (the plugin's checkpoint; the dense arm's radix
cache) and its n samples share it, reading it once per decode step. A finished
prompt's record (its sampled tokens; their log-probabilities, the softmax the
token was drawn from at the policy-gradient temperature; the finish reason; the
text) goes to samples-r<round>-s<shard>-<launch>.jsonl. Its rewards land in
rewards-*.jsonl (rl_rollout.py reward); from them rl_rollout.stream_selection
bounds DAPO's selection, and every prompt in flight at or past the bound is
aborted (its requests end and their memory returns) and none is claimed there.
The prompts before the bound all finish, whatever their length, so the groups
selected are those sampling every round in full gives.

`load` swaps an engine's weights for a new export and flushes every prompt the
old weights stored (the plugin's checkpoints, the radix cache).

    python scripts/rl_sglang.py check --config <config> --model <export>

runs the engine as the sampler does on the longest of the pool's first prompts
(the loop's pilot, first, one GPU) and prints a PASS / FAIL line per check:
STOP (a stopped sample ends with its stop token, a log-prob per token), ABORT (a
group cancelled mid-decode leaves the engine idle and flushable), RELOAD (the
same export reloaded: the flush succeeds and greedy samples are unchanged).

    python scripts/rl_sglang.py cycle --config <config> --model <export> --other <export>

runs one colocated service through four of its rounds without the trainer (the
memory resumed, an export loaded, one greedy group on the longest of the pool's
first prompts, the memory released): the start export, the other, the start
again, the other again. A round must give what the earlier round on the same
export gave: "SGLANG CYCLE REPEAT <arm> PASS|FAIL" (the tokens equal and the
log-probs within --tolerance), after "SGLANG CYCLE OTHER" (the two exports'
samples differ: a check that the rounds can tell them apart). --keep-memory
skips the release and resume (the reloads alone).
"""

import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # dms and sglang_atom from the checkout
sys.path.insert(0, str(ROOT / "scripts"))

import rl_rollout as rr  # noqa: E402

POLL = 2.0  # seconds between reads of the rewards while prompts run
_INDEX = re.compile(rb'^\{"index": (\d+),')


def engine_kwargs(cfg: dict, rl: dict, base: Path, seed: int, cuda: bool, colocated: bool = False) -> dict:
    """sglang.Engine keywords for the arm's policy at ``base``: the plugin's memory with
    prompt sharing (mw; sw on its gate-only path), or SGLang's own memory with its radix
    cache (dense), the shared prompt read once per decode step under rl.sglang_read_once,
    decode on the fused kernels under rl.sglang_fused (every arm, colocated or not);
    decode CUDA graphs and the overlap scheduler on CUDA; room for
    rl.sglang_prompts_in_flight groups and their warm-ups. ``colocated`` (beside the
    trainer, scripts/rl_persistent.py): the colocated memory fraction and read-once
    switch, and SGLang's memory saver on CUDA (its memory released between iterations)."""
    from sglang_atom import plugin

    n = rl["samples_per_prompt"]
    running = rl["sglang_prompts_in_flight"] * (n + 1)
    common = dict(max_running_requests=running, context_length=rl["max_model_len"], dtype="bfloat16",
                  chunked_prefill_size=rl["sampler_prefill_chunk"], random_seed=seed,
                  log_level="error", graphs=cuda, overlap=cuda)
    if cuda:
        common.update(cuda_graph_max_bs_decode=running)
    fraction = rl["sglang_mem_fraction_colocated"] if colocated else rl.get("sglang_mem_fraction")
    if fraction is not None:
        common.update(mem_fraction_static=float(fraction))
    if colocated and cuda:
        common.update(enable_memory_saver=True)
    read_once = rl["sglang_read_once_colocated"] if colocated else rl["sglang_read_once"]
    if rl["arm"] == "dense":
        return plugin.dense_server_args(str(base), read_once=read_once, fused=rl["sglang_fused"], **common)
    return plugin.server_args(str(base), gate_only=bool(cfg["dms"].get("multi_window_gate_only")), share=n,
                              read_once=read_once, fused=rl["sglang_fused"], **common)


def start(cfg: dict, rl: dict, base: Path, seed: int, colocated: bool = False):
    import sglang
    import torch

    from sglang_atom import plugin

    plugin.environment()
    plugin.install()
    return sglang.Engine(**engine_kwargs(cfg, rl, base, seed, torch.cuda.is_available(), colocated))


def load(engine, base: Path) -> None:
    """The engine's weights from the export at ``base`` (every tensor, the eviction ones
    included), then the cache flushed: no prompt stored under the old weights survives.
    The engine must be idle."""
    ok, message = engine.update_weights_from_disk(str(base))[:2]
    assert ok, f"weights from {base}: {message}"


class Claims:
    """The next prompt in pool order that no process holds and none sampled (an
    exclusive file per prompt; the loop clears them before each start, so a dead
    process's prompts are claimed again)."""

    def __init__(self, directory: Path, cursor: int, done: set):
        self.directory, self.at, self.done = directory, cursor, done
        directory.mkdir(parents=True, exist_ok=True)

    def take(self, bound: int):
        while self.at < bound:
            i, self.at = self.at, self.at + 1
            if i in self.done:
                continue
            try:
                os.close(os.open(self.directory / f"{i:07d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return i
            except FileExistsError:
                continue
        return None


def sampled_indices(iter_dir: Path) -> set:
    """The prompts whose records are complete in the iteration's sample files."""
    out = set()
    for path in iter_dir.glob("samples-r*-s*.jsonl"):
        with open(path, "rb") as f:
            for line in f:
                if line.endswith(b"\n") and (m := _INDEX.match(line)):
                    out.add(int(m.group(1)))
    return out


def group_samples(outs: list, n: int, eos: set, max_tokens: int, decode) -> list:
    """A group's n samples as the build reads them: the tokens to the first EOS
    (included), their log-probabilities, the finish reason, the text."""
    assert len(outs) == n, (len(outs), n)
    samples = []
    for o in outs:
        tokens = list(o["output_ids"])
        logp = [float(x[0]) for x in o["meta_info"]["output_token_logprobs"]]
        reason = (o["meta_info"]["finish_reason"] or {}).get("type")
        assert reason in ("stop", "length") and tokens and len(logp) == len(tokens), (reason, len(tokens), len(logp))
        assert (tokens[-1] in eos) if reason == "stop" else len(tokens) == max_tokens, (reason, tokens[-1:], len(tokens))
        samples.append({"completion_ids": tokens, "logprobs": logp, "finish_reason": reason,
                        "text": decode(tokens, skip_special_tokens=True)})
    return samples


async def stream(engine, prompt, rl: dict, iter_dir: Path, cursor: int, shard: int, launch: str, eos: set,
                 decode, done: set) -> Counter:
    """This process's share of the iteration (module docstring)."""
    loop = asyncio.get_running_loop()
    n, per_round = rl["samples_per_prompt"], rl["prompts_per_round"]
    limit = cursor + rl["max_rounds"] * per_round
    params = dict(n=n, temperature=rl["temperature"], top_p=rl["top_p"], top_k=-1, min_p=0.0,
                  max_new_tokens=rl["max_tokens"], stop_token_ids=sorted(eos))
    claims = Claims(iter_dir / "claims", cursor, done)
    in_flight, files, spans, stats = {}, {}, {}, Counter()
    bound, read_at = limit, 0.0

    async def one(i):
        p, ids = await loop.run_in_executor(None, prompt, i)
        began = time.time()
        outs = await engine.async_generate(input_ids=ids, sampling_params=params, return_logprob=True)
        # n = 1 is a single request: SGLang returns its output alone, not a list
        return p, ids, outs if isinstance(outs, list) else [outs], began

    try:
        while True:
            if time.time() - read_at >= POLL:
                verdicts = {i: rr.informative_group(v["rewards"])
                            for i, v in rr.read_streamed(iter_dir, "rewards-*.jsonl").items()}
                bound, read_at = rr.stream_selection(verdicts, cursor, rl["groups"], limit)[1], time.time()
            for i, task in in_flight.items():
                if i >= bound and not task.done():
                    task.cancel()  # SGLang aborts the prompt's warm-up and samples
            while len(in_flight) < rl["sglang_prompts_in_flight"] and (i := claims.take(bound)) is not None:
                in_flight[i] = asyncio.create_task(one(i))
            if not in_flight:
                break
            await asyncio.wait(in_flight.values(), timeout=POLL, return_when=asyncio.FIRST_COMPLETED)
            for i in [i for i, task in in_flight.items() if task.done()]:
                task = in_flight.pop(i)
                if task.cancelled():
                    stats["aborted"] += 1
                    print(f"SAMPLE prompt {i} aborted: past the selection's bound {bound}", flush=True)
                    continue
                p, ids, outs, began = task.result()
                samples = group_samples(outs, n, eos, rl["max_tokens"], decode)
                rnd = (i - cursor) // per_round
                if rnd not in files:
                    files[rnd] = open(iter_dir / f"samples-r{rnd}-s{shard}-{launch}.jsonl", "a")
                files[rnd].write(rr._sample_record(i, p, ids, samples))
                files[rnd].flush()
                ended, tokens = time.time(), sum(len(s["completion_ids"]) for s in samples)
                span = spans.setdefault(rnd, [began, ended, 0])
                span[0], span[1], span[2] = min(span[0], began), max(span[1], ended), span[2] + 1
                stats.update(prompts=1, tokens=tokens, **Counter(s["finish_reason"] for s in samples))
                read_at = 0.0  # its rewards come next
                print(f"SAMPLE prompt {i} round {rnd}: prompt {len(ids)} tokens, {n} x mean "
                      f"{tokens / n:.0f} tokens in {ended - began:.0f} s", flush=True)
    finally:
        for f in files.values():
            f.close()
        for task in in_flight.values():
            task.cancel()
    for rnd, (began, ended, count) in spans.items():
        (iter_dir / f"time-r{rnd}-s{shard}.json").write_text(json.dumps({"seconds": ended - began, "prompts": count}))
    return stats


def prompter(cfg: dict, rl: dict, model: Path):
    """(prompt, eos, decode): pool index -> (its row, its chat-template token ids, checked
    to leave rl.max_tokens of context), the EOS ids, the tokenizer's decode."""
    from transformers import AutoTokenizer

    rr.check_pool_meta(rl)
    base = model / "base"
    assert not (model / "adapter").exists(), "rl.sampler sglang serves whole weights, no adapter"
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer_name") or base if rl["arm"] == "mw" else base)
    eos = set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    pool = rr.LazyJsonl(rl["pool"])

    def prompt(i: int) -> tuple[dict, list]:
        p = rr.pool_prompt(pool, i, rl["seed"], rl["prompts_per_round"])
        text = tokenizer.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                             **rl["chat_template_kwargs"])
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert len(ids) + rl["max_tokens"] <= rl["max_model_len"], (
            f"pool prompt {i} leaves less than max_tokens {rl['max_tokens']} (pool stage filter drifted)")
        return p, ids

    return prompt, eos, tokenizer.decode


def sample_main(args, cfg: dict, rl: dict) -> None:
    """rl_rollout.py sample under rl.sampler sglang: this process's share of the iteration
    from --cursor (--round, --num-shards unused: the processes claim prompts)."""
    began = time.time()
    iter_dir = Path(args.iter_dir)
    iter_dir.mkdir(parents=True, exist_ok=True)
    base = Path(args.model) / "base"
    prompt, eos, decode = prompter(cfg, rl, Path(args.model))
    done = sampled_indices(iter_dir)
    launch = args.launch or str(os.getpid())
    print(f"SAMPLE iteration dir {iter_dir} from cursor {args.cursor} shard {args.shard}: {len(done)} prompts done, "
          f"model {args.model}, {rl['arm']} arm, sglang sampler, {rl['sglang_prompts_in_flight']} prompts in flight",
          flush=True)
    engine = start(cfg, rl, base, rl["seed"] * 1_000_003 + args.shard)
    try:
        stats = engine.loop.run_until_complete(
            stream(engine, prompt, rl, iter_dir, args.cursor, args.shard, launch, eos, decode, done))
    finally:
        engine.shutdown()
    seconds = time.time() - began
    print(f"SAMPLE DONE shard {args.shard}: {dict(stats)} in {seconds:.0f} s "
          f"({stats['tokens'] / max(seconds, 1e-9):.0f} tok/s)", flush=True)


def idle(engine, timeout: float = 600.0) -> None:
    """Wait until the engine runs nothing (its aborted requests drained): a flush then succeeds."""
    end = time.time() + timeout
    while not engine.flush_cache().success:
        assert time.time() < end, "the engine is still busy after the stream"
        time.sleep(1.0)


def next_iteration(run_root: Path, shard: int):
    """The next request for this shard: ("probe", None) when <run root>/PROBE asks for one
    it has not answered, ("iteration", dir) for an iteration whose weights the trainer
    published and it has not sampled, None once the run root holds STOP; waits for one."""
    while not (run_root / "STOP").exists():
        if (run_root / "PROBE").exists() and not (run_root / f"PROBED-s{shard}").exists():
            return "probe", None
        for weights in sorted(run_root.glob("iter-*/WEIGHTS")):
            it = weights.parent
            if not (it / f"SAMPLED-s{shard}").exists() and not (it / "BUILT").exists():
                return "iteration", it
        time.sleep(POLL)
    return None


def decode_path(engine) -> str:
    """The decode the engine was started with (its model config): fused or not, read once or not."""
    config = json.loads(engine.server_args.json_model_override_args or "{}")
    return f"{'fused' if config.get('dms_fused') else 'unfused'}{' read once' if config.get('dms_read_once') else ''}"


def probe(engine, rl: dict, prompt, model: Path, seconds: float) -> dict:
    """The sampling phase's memory beside the trainer: the memory resumed, the weights at
    ``model`` loaded, one group of rl.samples_per_prompt answers to the longest of the
    pool's first 16 prompts decoded for ``seconds`` and aborted, the memory released; the
    engine's decode path and the tokens its samples decoded (streamed) reported."""
    engine.resume_memory_occupation()
    load(engine, model / "base")
    ids = max((prompt(i)[1] for i in range(16)), key=len)
    params = dict(n=rl["samples_per_prompt"], temperature=rl["temperature"], top_p=rl["top_p"], top_k=-1,
                  max_new_tokens=rl["max_tokens"])
    decoded = {}

    async def group():
        outs = await engine.async_generate(input_ids=ids, sampling_params=params, return_logprob=True, stream=True)
        async for out in outs:
            decoded[out["index"]] = out["meta_info"]["completion_tokens"]

    async def run():
        task = asyncio.create_task(group())
        await asyncio.wait([task], timeout=seconds)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    began = time.time()
    engine.loop.run_until_complete(run())
    idle(engine)
    engine.release_memory_occupation()
    return {"prompt_tokens": len(ids), "began": began, "ended": time.time(), "decode": decode_path(engine),
            "samples": len(decoded), "tokens": sum(decoded.values())}


def serve_main(args) -> int:
    """One GPU's sampler service of the colocated loop (scripts/rl_persistent.py): the
    engine starts on the start export with the colocated settings and releases its memory
    (weights, KV pool, CUDA graphs) for the trainer, then writes READY-s<shard>. For each
    iteration whose WEIGHTS the trainer publishes, it resumes its memory, loads the
    weights (the cache flushed), streams the iteration (`stream`, the staged loop's),
    waits for the aborted requests to drain, releases its memory again and writes
    SAMPLED-s<shard> (FAILED-s<shard> with the error otherwise). A PROBE request (the
    trainer's fit) is answered by `probe`, then PROBED-s<shard>. Ends on <run root>/STOP."""
    import yaml

    cfg = yaml.safe_load(open(args.config))
    rl = rr.rl_settings(cfg)
    run_root, shard = Path(args.run_root), args.shard
    prompt, eos, decode = prompter(cfg, rl, Path(args.model))
    engine = start(cfg, rl, Path(args.model) / "base", rl["seed"] * 1_000_003 + shard, colocated=True)
    try:
        engine.release_memory_occupation()
        (run_root / f"READY-s{shard}").write_text(json.dumps({"pid": os.getpid()}))
        print(f"SERVE shard {shard}: ready, memory released", flush=True)
        while (request := next_iteration(run_root, shard)) is not None:
            kind, it = request
            if kind == "probe":
                ask = json.loads((run_root / "PROBE").read_text())
                done = probe(engine, rl, prompt, Path(ask["model"]), float(ask["seconds"]))
                (run_root / f"PROBED-s{shard}").write_text(json.dumps(done))
                print(f"SERVE shard {shard}: probe of a group on a {done['prompt_tokens']}-token prompt, "
                      f"{done['decode']} decode, {done['tokens']} tokens decoded by {done['samples']} of "
                      f"{rl['samples_per_prompt']} samples, memory released", flush=True)
                continue
            try:
                weights = json.loads((it / "WEIGHTS").read_text())
                began = time.time()
                engine.resume_memory_occupation()
                load(engine, Path(weights["model"]) / "base")
                stats = engine.loop.run_until_complete(stream(
                    engine, prompt, rl, it, weights["cursor"], shard, weights["launch"], eos, decode, sampled_indices(it)))
                idle(engine)
                engine.release_memory_occupation()
            except BaseException as e:
                (it / f"FAILED-s{shard}").write_text(f"{type(e).__name__}: {e}\n")
                raise
            seconds = time.time() - began
            (it / f"SAMPLED-s{shard}").write_text(json.dumps({**stats, "seconds": seconds}))
            print(f"SERVE {it.name} shard {shard}: {dict(stats)} in {seconds:.0f} s, memory released", flush=True)
    finally:
        engine.shutdown()
    return 0


def check_main(args) -> int:
    import yaml
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(open(args.config))
    rl = rr.rl_settings(cfg)
    base = Path(args.model) / "base"
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer_name") or base if rl["arm"] == "mw" else base)
    pool = rr.LazyJsonl(rl["pool"])
    rendered = [tokenizer.apply_chat_template(pool[i]["messages"], tokenize=False, add_generation_prompt=True,
                                              **rl["chat_template_kwargs"]) for i in range(min(args.prompts, len(pool)))]
    ids = max((tokenizer.encode(t, add_special_tokens=False) for t in rendered), key=len)
    n = rl["samples_per_prompt"]
    engine = start(cfg, rl, base, rl["seed"])
    results = {}
    try:
        print(f"CHECK INFO prompt {len(ids)} tokens, {n} samples; SGLang's KV budget "
              f"{engine.get_server_info().get('max_total_num_tokens')} dense tokens", flush=True)
        greedy = dict(n=2, temperature=0.0, max_new_tokens=64)
        before = engine.generate(input_ids=ids, sampling_params=greedy, return_logprob=True)
        stop = before[0]["output_ids"][3]
        out = engine.generate(input_ids=ids, sampling_params={**greedy, "stop_token_ids": [stop]}, return_logprob=True)[0]
        tokens = out["output_ids"]
        results["STOP"] = (out["meta_info"]["finish_reason"]["type"] == "stop" and tokens[-1] == stop and stop not in tokens[:-1]
                           and len(out["meta_info"]["output_token_logprobs"]) == len(tokens))

        async def abort() -> bool:
            task = asyncio.create_task(engine.async_generate(
                input_ids=ids, sampling_params=dict(n=n, temperature=rl["temperature"], max_new_tokens=rl["max_tokens"]),
                return_logprob=True))
            await asyncio.sleep(args.abort_after)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            end = time.time() + 300
            while time.time() < end:
                if (await engine.tokenizer_manager.flush_cache()).success:
                    return not task.done() or task.cancelled()
                await asyncio.sleep(1.0)
            return False

        results["ABORT"] = engine.loop.run_until_complete(abort())
        load(engine, base)
        after = engine.generate(input_ids=ids, sampling_params=greedy, return_logprob=True)
        results["RELOAD"] = [o["output_ids"] for o in after] == [o["output_ids"] for o in before]
    finally:
        engine.shutdown()
    arm = "sw" if rl["arm"] == "mw" and cfg["dms"].get("multi_window_gate_only") else rl["arm"]
    for name, ok in results.items():
        print(f"SGLANG CHECK {name} {arm} {'PASS' if ok else 'FAIL'}", flush=True)
    ok = len(results) == 3 and all(results.values())
    print(f"SGLANG CHECK {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def cycle_main(args) -> int:
    import yaml
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(open(args.config))
    rl = rr.rl_settings(cfg)
    exports = {"start": Path(args.model) / "base", "other": Path(args.other) / "base"}
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"].get("tokenizer_name") or exports["start"] if rl["arm"] == "mw" else exports["start"])
    pool = rr.LazyJsonl(rl["pool"])
    rendered = [tokenizer.apply_chat_template(pool[i]["messages"], tokenize=False, add_generation_prompt=True,
                                              **rl["chat_template_kwargs"]) for i in range(min(args.prompts, len(pool)))]
    ids = max((tokenizer.encode(t, add_special_tokens=False) for t in rendered), key=len)
    arm = "sw" if rl["arm"] == "mw" and cfg["dms"].get("multi_window_gate_only") else rl["arm"]
    greedy = dict(n=rl["samples_per_prompt"], temperature=0.0, max_new_tokens=args.tokens)
    engine = start(cfg, rl, exports["start"], rl["seed"], colocated=True)
    rounds = []
    try:
        print(f"CYCLE INFO {arm}: prompt {len(ids)} tokens, {greedy['n']} greedy samples of {args.tokens} tokens, "
              f"{decode_path(engine)} decode, memory {'kept' if args.keep_memory else 'released between rounds'}", flush=True)
        if not args.keep_memory:
            engine.release_memory_occupation()
        for name in ("start", "other", "start", "other"):
            if not args.keep_memory:
                engine.resume_memory_occupation()
            load(engine, exports[name])
            outs = engine.generate(input_ids=ids, sampling_params=greedy, return_logprob=True)
            rounds.append([(list(o["output_ids"]), [float(x[0]) for x in o["meta_info"]["output_token_logprobs"]])
                           for o in (outs if isinstance(outs, list) else [outs])])
            idle(engine)
            if not args.keep_memory:
                engine.release_memory_occupation()
            print(f"CYCLE round {len(rounds)} ({name}): first tokens {rounds[-1][0][0][:8]}", flush=True)
    finally:
        engine.shutdown()

    def against(a: list, b: list) -> dict:
        """Two rounds' samples: whether their tokens are equal, and the largest |log-prob difference|
        over each sample's tokens before the two first part."""
        same, gap = True, 0.0
        for (ta, la), (tb, lb) in zip(a, b):
            same &= ta == tb
            agree = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
            gap = max([gap] + [abs(x - y) for x, y in zip(la[:agree + 1], lb[:agree + 1])])
        return {"tokens_equal": same, "max_logprob_gap": round(gap, 6)}

    differ = against(rounds[0], rounds[1])
    told_apart = not differ["tokens_equal"] or differ["max_logprob_gap"] > args.tolerance
    repeats = {"start": against(rounds[0], rounds[2]), "other": against(rounds[1], rounds[3])}
    ok = told_apart and all(r["tokens_equal"] and r["max_logprob_gap"] <= args.tolerance for r in repeats.values())
    print(f"SGLANG CYCLE OTHER {arm} {'PASS' if told_apart else 'FAIL'} {json.dumps(differ)}", flush=True)
    print(f"SGLANG CYCLE REPEAT {arm} {'PASS' if ok else 'FAIL'} {json.dumps(repeats)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("check")
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", type=int, default=16, help="the longest of the pool's first prompts")
    p.add_argument("--abort-after", type=float, default=20.0, help="seconds of sampling before the cancel")
    p = sub.add_parser("cycle")
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True, help="the start export")
    p.add_argument("--other", required=True, help="an export of other weights of the same arm")
    p.add_argument("--prompts", type=int, default=16, help="the longest of the pool's first prompts")
    p.add_argument("--tokens", type=int, default=256, help="greedy tokens per sample")
    p.add_argument("--tolerance", type=float, default=1e-3, help="the largest |log-prob difference| of a repeated round")
    p.add_argument("--keep-memory", action="store_true", help="no release and resume between rounds")
    p = sub.add_parser("serve")
    p.add_argument("--config", required=True)
    p.add_argument("--run-root", required=True, help="the run's iteration dirs (the trainer's --run-root)")
    p.add_argument("--model", required=True, help="the start export the engine starts from")
    p.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    sys.exit({"check": check_main, "cycle": cycle_main, "serve": serve_main}[args.stage](args))
