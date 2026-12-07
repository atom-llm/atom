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
"""The prompt pool of the policy-gradient extend stage (scripts/rl_rollout.py).

  golongrl        Kwai-Klear/GoLongRL as released (pinned): a seeded random
                  subset of rl.pool_subset of its rows (their ids written to
                  subset-ids.json), each prompt measured as verl's
                  filter_overlong_prompts measures it (the chat template with the
                  generation prompt, tokenized) and dropped above
                  rl.max_input_tokens; the survivors in the subset's order ->
                  the config's rl.pool, pool-meta.json with the task mix of the
                  release, the subset and the pool.
  mrcr            the length sweep's prompts (scripts/train_step_profile.py
                  --pool): per length of --lengths the longest MRCR prompt
                  within it, from the GoLong evaluation's MRCR files
                  (python -m atom.eval.golong --prepare), measured the same way
                  and written as pool rows.
  lbv2            the same from LongBench v2 (python -m atom.eval.golong --prepare
                  <root> --tasks golong_lbv2), each item as the evaluation's
                  prompt with its document whole; --item i takes per length the
                  prompt i places below the longest within it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _write_jsonl(rows, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


# =============================================================================
# golongrl
# =============================================================================

GOLONGRL_REPO = "Kwai-Klear/GoLongRL"
GOLONGRL_REVISION = "34498d935a91b1f39c1e95f9dba6fcac90f04233"
GOLONGRL_SHARDS = tuple(f"data/train-{i:05d}-of-00011.parquet" for i in range(11))
GOLONGRL_ROWS = 22965


def golongrl_rows(paths):
    """The release's rows in shard order, each with its id (the row's index)."""
    import pyarrow.parquet as pq

    index = 0
    for path in paths:
        table = pq.read_table(path)
        for r in table.to_pylist():
            yield {"id": f"golongrl-{index:05d}", **r}
            index += 1


def prompt_ids(tokenizer, messages) -> list[int]:
    """The prompt's tokens as verl renders them: the chat template with the
    generation prompt, no other arguments (the agent loop's ids; the length
    filter_overlong_prompts measures)."""
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def _measure(job):
    tokenizer_name, messages = job
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = _tokenizer(tokenizer_name)
    return len(prompt_ids(_TOKENIZER, messages))


_TOKENIZER = None


def golongrl_pool(rows, tokenizer_name: str, subset: int, seed: int, max_prompt_tokens: int, workers: int = 1):
    """(pool rows, meta): the seeded subset of ``rows`` in its drawn order, the
    prompts above ``max_prompt_tokens`` dropped."""
    from multiprocessing import Pool

    import numpy as np
    from atom.third_party.golongrl.rewards import task_of

    rows = list(rows)
    order = np.random.default_rng(seed).permutation(len(rows))[:subset].tolist()
    chosen = [rows[i] for i in order]
    jobs = [(tokenizer_name, list(r["prompt"])) for r in chosen]
    if workers > 1:
        with Pool(workers) as pool:
            lengths = pool.map(_measure, jobs, chunksize=4)
    else:
        lengths = [_measure(job) for job in jobs]
    pool_rows = [{"id": r["id"], "source": r["data_source"], "messages": list(r["prompt"]),
                  "meta": {"ground_truth": r["reward_model"]["ground_truth"], "extra_info": r["extra_info"],
                           "ability": r["ability"], "prompt_tokens": n}}
                 for r, n in zip(chosen, lengths) if n <= max_prompt_tokens]

    def mix(items):
        return dict(sorted(Counter(task_of(r["data_source"], r["extra_info"]) for r in items).items()))

    kept = {r["id"] for r in pool_rows}
    meta = {"repo": GOLONGRL_REPO, "revision": GOLONGRL_REVISION, "release_rows": len(rows), "subset": len(chosen),
            "seed": seed, "max_prompt_tokens": max_prompt_tokens, "rows": len(pool_rows), "block": None,
            "dropped_overlong": len(chosen) - len(pool_rows),
            "prompt_tokens": {f"p{p}": float(np.percentile(lengths, p)) for p in (5, 50, 95, 100)},
            "task_mix": {"release": mix(rows), "subset": mix(chosen), "pool": mix([r for r in chosen if r["id"] in kept])}}
    return pool_rows, [r["id"] for r in chosen], meta


def golongrl_main(args) -> None:
    import shutil

    import yaml
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE

    rl = yaml.safe_load(open(args.config))["rl"]
    out = Path(rl["pool"])
    if (out.parent / "pool-meta.json").exists():
        print(f"GOLONGRL EXISTS {out}")
        return
    info = HfApi().dataset_info(GOLONGRL_REPO, revision=GOLONGRL_REVISION, files_metadata=True)
    size = sum(s.size for s in info.siblings if s.rfilename in GOLONGRL_SHARDS)
    # the parquet shards in the cache, and the pool (the prompts' text, about the shards' size again)
    for where, need in ((HF_HUB_CACHE, size), (out.parent, size)):
        Path(where).mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(where).free
        assert free > 2 * need, f"disk preflight: {where} has {free / 2**30:.1f} GiB free, needs {2 * need / 2**30:.1f}"
    print(f"GOLONGRL {GOLONGRL_REPO}@{GOLONGRL_REVISION[:8]}: {len(GOLONGRL_SHARDS)} shards, {size / 2**30:.2f} GiB", flush=True)
    paths = [hf_hub_download(GOLONGRL_REPO, f, repo_type="dataset", revision=GOLONGRL_REVISION) for f in GOLONGRL_SHARDS]
    rows, ids, meta = golongrl_pool(golongrl_rows(paths), args.tokenizer, rl["pool_subset"], rl["seed"],
                                    rl["max_input_tokens"], args.workers)
    assert meta["release_rows"] == GOLONGRL_ROWS, meta["release_rows"]
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "subset-ids.json").write_text(json.dumps(ids))
    _write_jsonl(rows, out)
    (out.parent / "pool-meta.json").write_text(json.dumps(meta, indent=1))
    print(f"GOLONGRL DONE subset={meta['subset']} rows={meta['rows']} dropped_overlong={meta['dropped_overlong']} "
          f"prompt_tokens={meta['prompt_tokens']} out={out}")
    for name, counts in meta["task_mix"].items():
        print(f"GOLONGRL MIX {name}: {counts}")


# =============================================================================
# mrcr
# =============================================================================

MRCR_FILES = ("mrcr/mrcr_0_128K.jsonl", "mrcr/mrcr_128K_512K.jsonl")
MRCR_LONG_FILE = "mrcr/mrcr_512K_1M.jsonl"  # read for lengths above the second file's 512K


def mrcr_files(lengths) -> tuple:
    return MRCR_FILES + ((MRCR_LONG_FILE,) if max(lengths) > 524288 else ())


def mrcr_rows(root, files=MRCR_FILES):
    """The MRCR items of ``root`` (the GoLong evaluation's data) with their messages."""
    for name in files:
        with open(Path(root) / name, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    messages = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
                    yield {"id": f"mrcr-{r['id']}", "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}


def sweep_pool(rows, tokenizer_name: str, lengths, workers: int = 1, source: str = "mrcr", item: int = 0):
    """Pool rows: per length of ``lengths`` the prompt of ``rows`` ``item`` places below the
    longest within it."""
    from multiprocessing import Pool

    rows = list(rows)
    jobs = [(tokenizer_name, r["messages"]) for r in rows]
    if workers > 1:
        with Pool(workers) as pool:
            sizes = pool.map(_measure, jobs, chunksize=4)
    else:
        sizes = [_measure(job) for job in jobs]
    picked = {}
    for limit in sorted(lengths):
        within = sorted((i for i, n in enumerate(sizes) if n <= limit), key=lambda i: -sizes[i])
        if len(within) <= item:
            raise SystemExit(f"FATAL no {source.upper()} prompt of at most {limit} tokens" + (f" at item {item}" if item else ""))
        picked[within[item]] = limit
    return [{"id": rows[i]["id"], "source": source, "messages": rows[i]["messages"], "meta": {"prompt_tokens": sizes[i]}}
            for i in picked]


def mrcr_main(args) -> None:
    lengths = [int(n) for n in args.lengths.split(",")]
    files = mrcr_files(lengths)
    missing = [name for name in files if not (Path(args.data) / name).exists()]
    if missing:
        raise SystemExit(f"FATAL {missing} missing under {args.data} (python -m atom.eval.golong --prepare {args.data} "
                         f"--tasks golong_mrcr golong_mrcr_128k_512k{' golong_mrcr_512k_1m' if len(files) > 2 else ''})")
    rows = sweep_pool(mrcr_rows(args.data, files), args.tokenizer, lengths, args.workers)
    _write_jsonl(rows, args.out)
    print(f"MRCR DONE rows={len(rows)} prompt_tokens={[r['meta']['prompt_tokens'] for r in rows]} out={args.out}")


# =============================================================================
# lbv2
# =============================================================================

LBV2_FILE = "lbv2/data.json"


def lbv2_rows(root):
    """The LongBench v2 items of ``root`` (the GoLong evaluation's data) as the evaluation's
    prompt, the document whole."""
    from atom.eval.golong import LBV2_TEMPLATE

    for r in json.load(open(Path(root) / LBV2_FILE, encoding="utf-8")):
        choices = "\n".join(f"{c}) {r['choice_' + c]}" for c in "ABCD")
        message = LBV2_TEMPLATE.format(document=r["context"], question=r["question"], choices=choices, letters="A,B,C,D")
        yield {"id": f"lbv2-{r['_id']}", "messages": [{"role": "user", "content": message}]}


def lbv2_main(args) -> None:
    if not (Path(args.data) / LBV2_FILE).exists():
        raise SystemExit(f"FATAL {LBV2_FILE} missing under {args.data} (python -m atom.eval.golong --prepare {args.data} "
                         f"--tasks golong_lbv2)")
    lengths = [int(n) for n in args.lengths.split(",")]
    rows = sweep_pool(lbv2_rows(args.data), args.tokenizer, lengths, args.workers, source="lbv2", item=args.item)
    _write_jsonl(rows, args.out)
    print(f"LBV2 DONE rows={len(rows)} item={args.item} prompt_tokens={[r['meta']['prompt_tokens'] for r in rows]} out={args.out}")


# =============================================================================
# CLI
# =============================================================================


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("golongrl")
    c.add_argument("--config", required=True, help="the training config (rl: pool, pool_subset, seed, max_input_tokens)")
    c.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Thinking-2507")
    c.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("mrcr")
    c.add_argument("--data", required=True, help="the GoLong evaluation's data root (mrcr/)")
    c.add_argument("--lengths", required=True, help="comma list of prompt lengths in tokens")
    c.add_argument("--out", required=True, help="the pool file")
    c.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Thinking-2507")
    c.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("lbv2")
    c.add_argument("--data", required=True, help="the GoLong evaluation's data root (lbv2/)")
    c.add_argument("--lengths", required=True, help="comma list of prompt lengths in tokens")
    c.add_argument("--item", type=int, default=0, help="places below the longest prompt within each length")
    c.add_argument("--out", required=True, help="the pool file")
    c.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Thinking-2507")
    c.add_argument("--workers", type=int, default=1)
    args = p.parse_args(argv)
    {"golongrl": golongrl_main, "mrcr": mrcr_main, "lbv2": lbv2_main}[args.cmd](args)


if __name__ == "__main__":
    main()
    # the output is written; the NVIDIA container's interpreter can abort at
    # finalisation (pyarrow and datasets threads), so skip it
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
