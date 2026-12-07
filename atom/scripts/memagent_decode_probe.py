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
"""MemAgent's decode on the extend stage's prompts (arXiv 2507.02259; the templates and the turn loop
of its recurrent/impls/memory.py), untrained, on one GPU through vLLM.

Every conversation reads its prompt's context in chunks of --chunk tokens; each turn (one user
message) rewrites a text memory from the problem, the memory and the chunk, and a final turn answers
from the problem and the memory alone, in the format the row's reward reads: MemAgent's boxed final
template for the maths rows (math_verify parses the box), the same template without the box for the
others, whose problems name their own format (GoLongRL's exact-match rule scores a boxed answer 0). The context is the row's user turn, or a multi-turn row's whole
conversation (each message as "role: content"); the problem is the last user turn, its head and tail
(--problem tokens in all) when longer.
The model thinks before every output: a turn's memory is its text after the last </think>, clipped
to --memory tokens; a turn capped inside its thinking keeps the previous memory. --memory-thinking off
closes the thinking the chat template opens before a memory turn's output starts (the empty thinking
block of the Qwen3 templates), so the whole output is the memory, as in MemAgent's own setup (base
models without thinking, --turn-max-tokens 1024 there); the final turn thinks either way.

The prompts are --prompts of the iteration's first --window pool prompts (cursor 0: the prompts
every arm sampled first), spread over their lengths; --samples conversations each. Every
conversation is submitted at once and starts its next turn as soon as its last one ends, so the
engine's continuous batching keeps the GPU at its capacity for as long as more conversations are in
flight than fit (probe more conversations than fit: the throughput of a half-empty batch is not an
update's). Prints per prompt-length bin the turns, the tokens generated per memory turn and per
final turn, the shares capped and with a closed thinking; the generated tokens per second over the
whole probe and over the middle half of its wall time, with the mean turns in flight (running or
queued) there; and, as an ESTIMATE from the window's lengths, the turns, generated tokens and
processed tokens of one update and its sampling time on --gpus GPUs at the middle half's throughput.
Writes the conversations (final texts, per-turn counts) to --out, one record per prompt with its
samples, which rl_rollout.golongrl_reward scores.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_rollout as rr  # noqa: E402

# MemAgent's recurrent/impls/memory.py, with the section before the memory: the conversations of one
# prompt then share a turn's prompt up to their memories (the problem and the chunk)
TEMPLATE = """You are presented with a problem, a section of an article that may contain the answer to the problem, and a previous memory. Please read the provided section carefully and update the memory with the new information that helps to answer the problem. Be sure to retain all relevant details from the previous memory while adding any new, useful information.

<problem>
{prompt}
</problem>

<section>
{chunk}
</section>

<memory>
{memory}
</memory>

Updated memory:
"""

TEMPLATE_FINAL_BOXED = """You are presented with a problem and a previous memory. Please answer the problem based on the previous memory and put the answer in \\boxed{{}}.

<problem>
{prompt}
</problem>

<memory>
{memory}
</memory>

Your answer:
"""

# the boxed template without its box: the problem's own answer format stands
TEMPLATE_FINAL = TEMPLATE_FINAL_BOXED.replace(" and put the answer in \\boxed{{}}", "")
assert TEMPLATE_FINAL != TEMPLATE_FINAL_BOXED and "boxed" not in TEMPLATE_FINAL
THINK_OPEN, THINK_EMPTY = "<think>\n", "\n</think>\n\n"  # the generation prompt's end, and what makes it Qwen3's empty thinking block

NO_MEMORY = "No previous memory"


def context_of(row: dict) -> str:
    """The text MemAgent reads in chunks: the user turn, or a multi-turn row's whole conversation."""
    messages = row["messages"]
    return messages[0]["content"] if len(messages) == 1 else "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)


class Conversation:
    """One sample of one prompt: its turns, its memory, its final answer."""

    def __init__(self, index: int, row: dict, tokenizer, args, template_kwargs: dict):
        user = row["messages"][-1]
        self.index, self.row, self.tokenizer, self.args, self.kwargs = index, row, tokenizer, args, template_kwargs
        self.ids = tokenizer.encode(context_of(row), add_special_tokens=False)
        question, half = tokenizer.encode(user["content"], add_special_tokens=False), args.problem // 2
        self.problem = (user["content"] if len(question) <= args.problem else
                        tokenizer.decode(question[:half]) + "\n\n...\n\n" + tokenizer.decode(question[-half:]))
        self.chunks = math.ceil(len(self.ids) / args.chunk)
        self.step, self.memory, self.turns, self.final, self.done = 0, NO_MEMORY, [], None, False

    def next_turn(self) -> tuple[str, int]:
        """The next turn's rendered prompt and its output budget."""
        if self.step < self.chunks:
            chunk = self.tokenizer.decode(self.ids[self.step * self.args.chunk:(self.step + 1) * self.args.chunk])
            message, budget = TEMPLATE.format(prompt=self.problem, memory=self.memory, chunk=chunk), self.args.turn_max_tokens
        else:
            template = TEMPLATE_FINAL_BOXED if "math" in self.row["source"] else TEMPLATE_FINAL
            message, budget = template.format(prompt=self.problem, memory=self.memory), self.args.final_max_tokens
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                                  add_generation_prompt=True, **self.kwargs)
        if self.step < self.chunks and self.args.memory_thinking == "off":
            assert text.endswith(THINK_OPEN), f"the chat template does not open a thinking: {text[-40:]!r}"
            text += THINK_EMPTY
        return text, budget

    def take(self, out: dict) -> None:
        closed = "</think>" in out["text"] or (self.step < self.chunks and self.args.memory_thinking == "off")
        turn = {"input": out["input_tokens"], "output": out["output_tokens"], "closed": closed, "finish": out["finish"]}
        if self.step < self.chunks:
            if closed:
                ids = self.tokenizer.encode(out["text"].rsplit("</think>", 1)[-1].strip(), add_special_tokens=False)
                self.memory = self.tokenizer.decode(ids[:self.args.memory])
                turn["memory"] = min(len(ids), self.args.memory)
            self.step += 1
        else:
            self.final, self.done = out, True
        self.turns.append(turn)


class VllmEngine:
    """vLLM's async engine (continuous batching), at the RL rollouts' temperature and nucleus: one
    request per turn."""

    def __init__(self, model: str, args, temperature: float, top_p: float):
        from vllm import AsyncEngineArgs, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.async_llm import AsyncLLM

        self.sampling = lambda budget: SamplingParams(temperature=temperature, top_p=top_p, max_tokens=budget,
                                                      output_kind=RequestOutputKind.FINAL_ONLY)
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed))
        self.requests = 0

    async def one(self, prompt: str, budget: int) -> dict:
        self.requests += 1
        last = None
        async for output in self.llm.generate(request_id=f"turn-{self.requests}", prompt=prompt,
                                              sampling_params=self.sampling(budget)):
            last = output
        o = last.outputs[0]
        return {"text": o.text, "output_tokens": len(o.token_ids), "input_tokens": len(last.prompt_token_ids),
                "finish": o.finish_reason}

    def close(self) -> None:
        self.llm.shutdown()


def make_engine(model: str, args, rl: dict):
    return VllmEngine(model, args, rl["temperature"], rl["top_p"])


def _bin(tokens: int) -> str:
    return "<16K" if tokens < 16384 else "16-64K" if tokens < 65536 else "64-128K" if tokens < 131072 else ">=128K"


def _mean(values) -> float:
    return statistics.fmean(values) if values else float("nan")


async def converse(conversations: list, engine) -> list:
    """Every conversation at once, each turn submitted when the conversation's last one ends:
    (start, end, generated tokens) of every turn."""
    spans = []

    async def run(c):
        while not c.done:
            text, budget = c.next_turn()
            started = time.time()
            out = await engine.one(text, budget)
            c.take(out)
            spans.append((started, time.time(), out["output_tokens"]))

    await asyncio.gather(*(run(c) for c in conversations))
    return spans


def throughput(spans: list, begin: float, end: float) -> tuple[float, float]:
    """(generated tokens per second, mean turns in flight) over [begin, end]: a turn's tokens are
    spread evenly over its span."""
    seconds = max(end - begin, 1e-9)
    overlap = [max(0.0, min(e, end) - max(s, begin)) for s, e, _ in spans]
    tokens = sum(n * o / max(e - s, 1e-9) for (s, e, n), o in zip(spans, overlap))
    return tokens / seconds, sum(overlap) / seconds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="an extend RL config: its pool, base model and sampling")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--window", type=int, default=256, help="the iteration's first prompts (cursor 0)")
    parser.add_argument("--chunk", type=int, default=5000)
    parser.add_argument("--memory", type=int, default=1024)
    parser.add_argument("--problem", type=int, default=1024)
    parser.add_argument("--turn-max-tokens", type=int, default=8192)
    parser.add_argument("--memory-thinking", choices=("on", "off"), default="on", help="off: memory turns start after an empty thinking block")
    parser.add_argument("--final-max-tokens", type=int, default=None, help="default: the config's rl.max_tokens")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--gpus", type=int, default=4, help="the GPUs an arm samples on, for the estimate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    rl = rr.rl_settings(cfg)
    args.final_max_tokens = args.final_max_tokens or rl["max_tokens"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(rl["base_model"])
    pool = rr.LazyJsonl(rl["pool"])
    window = min(args.window, len(pool))
    rows = [rr.pool_prompt(pool, i, rl["seed"], rl["prompts_per_round"]) for i in range(window)]
    lengths = [len(tokenizer.encode(context_of(r), add_special_tokens=False)) for r in rows]
    by_length = sorted(range(window), key=lambda i: lengths[i])
    picks = min(args.prompts, window)
    chosen = sorted({by_length[round(k * (window - 1) / max(picks - 1, 1))] for k in range(picks)})
    print(f"MEMAGENT PROBE {len(chosen)} prompts x {args.samples} samples, contexts "
          f"{min(lengths[i] for i in chosen)}-{max(lengths[i] for i in chosen)} tokens, chunk {args.chunk}, memory "
          f"{args.memory}, turn budget {args.turn_max_tokens}, memory thinking {args.memory_thinking}, final budget {args.final_max_tokens}", flush=True)
    kwargs = dict(rl["chat_template_kwargs"])
    conversations = [Conversation(i, rows[i], tokenizer, args, kwargs) for i in chosen for _ in range(args.samples)]

    async def probe():
        engine = make_engine(rl["base_model"], args, rl)  # inside the loop its requests run on
        began = time.time()
        spans = await converse(conversations, engine)
        return engine, spans, began, time.time()

    engine, spans, began, ended = asyncio.run(probe())
    wall = ended - began
    whole, _ = throughput(spans, began, ended)
    rate, in_flight = throughput(spans, began + wall / 4, ended - wall / 4)
    print(f"MEMAGENT THROUGHPUT {whole:.0f} generated tokens per second over the probe; {rate:.0f} over the middle "
          f"half of its {wall:.0f} s, {in_flight:.1f} turns in flight there (running or queued)", flush=True)

    memory_turns = [t for c in conversations for t in c.turns[:-1]]
    final_turns = [c.turns[-1] for c in conversations]
    for name in ("<16K", "16-64K", "64-128K", ">=128K"):
        group = [c for c in conversations if _bin(len(c.ids)) == name]
        if not group:
            continue
        mem = [t for c in group for t in c.turns[:-1]]
        fin = [c.turns[-1] for c in group]
        print(f"MEMAGENT BIN {name}: {len(group) // args.samples} prompts, turns per sample "
              f"{_mean([len(c.turns) for c in group]):.1f}, memory turn output {_mean([t['output'] for t in mem]):.0f} "
              f"tokens (p90 {sorted(t['output'] for t in mem)[int(0.9 * (len(mem) - 1))] if mem else 0}), closed "
              f"{_mean([t['closed'] for t in mem]):.3f}, capped {_mean([t['finish'] == 'length' for t in mem]):.3f}, "
              f"memory {_mean([t.get('memory', 0) for t in mem if t['closed']]):.0f} tokens; final output "
              f"{_mean([t['output'] for t in fin]):.0f} tokens, capped {_mean([t['finish'] == 'length' for t in fin]):.3f}", flush=True)
    total_turns = len(memory_turns) + len(final_turns)
    per_turn = wall / total_turns
    print(f"MEMAGENT TOTAL {len(conversations)} samples, {total_turns} turns in {wall:.0f} s ({per_turn:.2f} s per turn), "
          f"generated {sum(t['output'] for c in conversations for t in c.turns)} tokens, input "
          f"{sum(t['input'] for c in conversations for t in c.turns)} tokens", flush=True)

    # ESTIMATE: one update over the window's prompts, rl.samples_per_prompt samples each, at the probe's means
    n = rl["samples_per_prompt"]
    mem_in, mem_out = _mean([t["input"] for t in memory_turns]), _mean([t["output"] for t in memory_turns])
    fin_in, fin_out = _mean([t["input"] for t in final_turns]), _mean([t["output"] for t in final_turns])
    chunks = [math.ceil(x / args.chunk) for x in lengths]
    turns = n * sum(k + 1 for k in chunks)
    generated = n * sum(k * mem_out + fin_out for k in chunks)
    processed = n * sum(k * (mem_in + mem_out) + fin_in + fin_out for k in chunks)
    trained = processed * min(rl["groups"] / window, 1.0)
    print(f"MEMAGENT ESTIMATE per update ({window} prompts x {n} samples): {turns} turns, {generated / 1e6:.1f}M generated "
          f"tokens, {processed / 1e6:.1f}M processed tokens; training rows of {rl['groups']} groups {trained / 1e6:.1f}M "
          f"tokens; sampling {generated / max(rate, 1e-9) / args.gpus / 3600:.2f} h on {args.gpus} GPUs at {rate:.0f} "
          f"generated tokens per second per GPU (the middle half)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i in chosen:
            group = [c for c in conversations if c.index == i]
            r = group[0].row
            f.write(json.dumps({"index": i, "id": r["id"], "source": r["source"], "meta": r["meta"],
                                "prompt_tokens": len(group[0].ids), "chunks": group[0].chunks,
                                "samples": [{"text": c.final["text"], "finish_reason": c.final["finish"], "turns": c.turns}
                                            for c in group]}) + "\n")
    print(f"MEMAGENT DONE -> {out}", flush=True)
    engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
