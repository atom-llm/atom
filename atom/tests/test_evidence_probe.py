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
"""scripts/evidence_probe.py on a tiny multi-window student on CPU: the question's attention against
the eager attention of the same weights, the held positions read from the cache (chunked as single
shot), and the rows of a student that keeps everything and of one that evicts; --lifetimes on a
multi-window and a one-shot student: the release points against the held positions and across chunk
sizes, the reduced arrays against the full ones."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
TOKENIZER = "Qwen/Qwen3-4B-Thinking-2507"
POEM = "roses bloom in the quiet morning light " * 6 + "under amber skies"


def _student(path: Path, evicting: bool, one_shot: bool = False) -> None:
    from transformers import AutoTokenizer

    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom
    from helpers import tiny_qwen3_dms_config

    torch.manual_seed(0)
    config = tiny_qwen3_dms_config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                                   dms_window_size=8, dms_multi_window_enabled=True, dms_multi_window_score_scale=50.0,
                                   dms_multi_window_initial_alpha_bias=0.0 if evicting else 100.0,
                                   **(dict(dms_multi_window_gate_only=True, dms_multi_window_scorer=None) if one_shot else {}))
    model = Qwen3ForCausalLMAtom(config)
    if evicting:  # the scorer (one-shot: the gate) starts at zero: give it something to decide with
        for layer in model.model.layers:
            if one_shot:
                torch.nn.init.normal_(layer.self_attn.dms_proj_alpha.weight, std=0.3)
            else:
                torch.nn.init.normal_(layer.self_attn.dms_multi_window_qk_scorer, std=0.5)
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(path)


def _items(tokenizer) -> dict:
    turns = [("write a poem about roses", POEM), ("write a poem about tides", "waves fold over the grey sand " * 7),
             ("write a poem about roses", "petals fall on the old stone wall " * 6)]
    messages = [m for user, reply in turns for m in ({"role": "user", "content": user}, {"role": "assistant", "content": reply})]
    messages.append({"role": "user", "content": "Prepend zq9 to the 1st poem about roses"})
    mrcr = {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            "gold": {"answer": "zq9" + POEM, "prefix": "zq9"}, "meta": {"id": "2needle_00000"}}
    question = "Please read the following text.\n" + "The ledger lists forty one sheep in the north field. " * 12 + "How many sheep?"
    doc = {"text": tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True),
           "gold": {"answer": "41", "type": "int"}, "meta": {"id": "d0"}}
    return {"golong_mrcr": [mrcr], "golong_docmath": [doc]}


def _run(tmp_path, monkeypatch, evicting: bool) -> list[dict]:
    from transformers import AutoTokenizer

    import evidence_probe as probe
    from atom.eval import golong

    model = tmp_path / ("evicting" if evicting else "keeping")
    _student(model, evicting)
    items = _items(AutoTokenizer.from_pretrained(model))
    monkeypatch.setattr(golong, "load_golong_task", lambda task, tok, root=None: (items[task], None, {}))
    out = tmp_path / f"{model.name}.jsonl"
    assert probe.main(["--model", str(model), "--tasks", "golong_mrcr", "golong_docmath", "--out", str(out),
                       "--obs", "32", "--prefill-chunk", "16"]) == 0
    return [json.loads(line) for line in out.read_text().splitlines()]


@pytest.fixture
def tokenizer_cached():
    from transformers import AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(TOKENIZER)
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer not in the HF cache")


def test_a_student_that_keeps_everything_evicts_no_attention(tmp_path, monkeypatch, tokenizer_cached):
    rows = _run(tmp_path, monkeypatch, evicting=False)
    mrcr, doc = rows
    for row in rows:
        assert row["evicted_mass"] == 0 and row["held_share"] == 1 and 0 < row["context_attention"] <= 1, row
    assert mrcr["target_tokens"] > 20 and mrcr["target_held"] == 1 and mrcr["target_slices_held_90"] == 1, mrcr
    assert mrcr["target_runs"] == 1 and mrcr["other_turns_held"] == 1, mrcr
    # the question is the last user turn (shorter than --obs); one user turn: the last --obs positions
    assert mrcr["question_tokens"] < 32 and doc["question_tokens"] == 32, rows


def test_an_evicting_student_and_the_question_attention(tmp_path, monkeypatch, tokenizer_cached):
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    import evidence_probe as probe
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    rows = _run(tmp_path, monkeypatch, evicting=True)
    for row in rows:
        assert 0 < row["held_share"] < 1 and 0 <= row["evicted_mass"] <= 1 and len(row["evicted_mass_per_layer"]) == 2, row
        assert row["evicted_mass_median"] <= row["evicted_mass_p90"] <= 1, row
    assert rows[0]["target_tokens"] > 20 and 0 <= rows[0]["target_held"] <= 1 and rows[0]["other_turns_held"] is not None

    model = tmp_path / "evicting"
    tokenizer = AutoTokenizer.from_pretrained(model)
    ids = torch.tensor([tokenizer(_items(tokenizer)["golong_docmath"][0]["text"]).input_ids])
    student = Qwen3ForCausalLMAtom.from_pretrained(model, dtype=torch.float32).eval()
    dense = Qwen3ForCausalLMAtom.from_pretrained(model, dtype=torch.float32, dms_disable_eviction=True).eval()
    # the exact chunked prefill holds what the single-shot prefill holds
    assert torch.equal(probe.held_positions(student, ids, 16), probe.held_positions(student, ids, 0))
    start = ids.shape[1] - 32
    mass = probe.question_attention(dense, ids, start)
    # the same weights under stock transformers' eager attention: the question rows, the query heads per KV head
    eager = Qwen3ForCausalLM.from_pretrained(model, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        attentions = eager(input_ids=ids, output_attentions=True).attentions
    reference = torch.stack([a[0, :, start:, :start].reshape(2, 2, 32, start).mean(dim=(1, 2)) for a in attentions])
    assert torch.allclose(mass, reference, atol=1e-5), (mass - reference).abs().max()


@pytest.mark.parametrize("one_shot", [False, True])
def test_the_lifetimes_of_a_multi_window_and_a_one_shot_student(tmp_path, monkeypatch, tokenizer_cached, one_shot):
    import numpy as np
    from transformers import AutoTokenizer

    import evidence_probe as probe
    from atom.eval import golong
    from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom

    model = tmp_path / "student"
    _student(model, evicting=True, one_shot=one_shot)
    tokenizer = AutoTokenizer.from_pretrained(model)
    items = _items(tokenizer)
    items["golong_docmath"] += [{**items["golong_docmath"][0], "text": items["golong_docmath"][0]["text"] + pad, "meta": {"id": name}}
                                for name, pad in (("d1", " and goats"), ("d2", " and goats and hens and geese"))]
    student = Qwen3ForCausalLMAtom.from_pretrained(model, dtype=torch.float32).eval()
    ids = torch.tensor([tokenizer(items["golong_mrcr"][0]["text"]).input_ids])
    n = ids.shape[1]
    fine, _, sizes = probe.release_points(student, ids, 8)
    coarse, occupancy, _ = probe.release_points(student, ids, 32)
    fine_ends, ends = probe.chunk_ends(n, 8), probe.chunk_ends(n, 32)
    held = probe.held_positions(student, ids, 0)
    # held at the end = the single-shot prefill's memory, at either chunk; some positions leave, some stay
    assert torch.equal(fine == len(fine_ends), held) and torch.equal(coarse == len(ends), held)
    assert 0 < held[:, :, :-8].float().mean() < 1 and torch.equal(sizes[-1], held.sum(-1))
    # the coarse release point is the first coarse chunk ending at or after the fine one's end
    expected = torch.searchsorted(torch.tensor(ends), torch.tensor(fine_ends + [n + 1])[fine.long()])
    assert torch.equal(coarse.long(), expected)
    if one_shot:  # one decision per position, at its first crossing: released within a window of its writing or never
        end = torch.tensor(fine_ends)[fine.long().clamp(max=len(fine_ends) - 1)]
        assert bool(((end - torch.arange(n) <= 2 * 8) | held).all())

    monkeypatch.setattr(golong, "load_golong_task", lambda task, tok, root=None: (items[task], None, {"rope_scaling": None}))
    full = tmp_path / "full.json"
    full.write_text(json.dumps({"golong_mrcr": ["2needle_00000"], "golong_docmath": ["d1"]}))
    out = tmp_path / "life"
    assert probe.main(["--lifetimes", "--model", str(model), "--tasks", "golong_mrcr", "golong_docmath", "--out", str(out),
                       "--prefill-chunk", "32", "--per-task", "2", "--full-ids", str(full)]) == 0
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    if one_shot:  # saved with the multi-window path off, as extraction writes it: the same rows
        saved = json.loads((model / "config.json").read_text())
        saved.update(dms_multi_window_enabled=False, dms_multi_window_gate_only=False, dms_multi_window_key_gate=False)
        (model / "config.json").write_text(json.dumps(saved))
        assert probe.main(["--lifetimes", "--model", str(model), "--tasks", "golong_mrcr", "golong_docmath", "--out",
                           str(tmp_path / "off"), "--prefill-chunk", "32", "--per-task", "2", "--full-ids", str(full)]) == 0
        assert (tmp_path / "off" / "rows.jsonl").read_text() == (out / "rows.jsonl").read_text()
    # two docmath items by length rank (the shortest and the longest) and the one named in full
    assert [(r["task"], r["id"]) for r in rows] == [("golong_mrcr", "2needle_00000")] + [("golong_docmath", i) for i in ("d0", "d1", "d2")]
    mrcr = rows[0]
    a, b = mrcr["target"]
    assert mrcr["ends"] == ends and b - a > 20 and len(mrcr["turns"]) == 3 and mrcr["turns"][0][0] <= a < mrcr["turns"][0][1]
    assert mrcr["target_held"] == round(float(held[:, :, a:b].float().mean()), 4) and mrcr["held_share"] == round(float(held.float().mean()), 4)
    assert mrcr["entries_held"][-1] == round(float(held.sum(-1).float().mean()), 1)
    dumped = np.load(out / "full" / "golong_mrcr.2needle_00000.layers0-1.npz")["release"]
    meta = np.load(out / "full" / "golong_mrcr.2needle_00000.meta.npz")
    assert dumped.dtype == np.uint8 and np.array_equal(dumped, coarse.numpy()) and np.array_equal(meta["input_ids"], ids[0].numpy())
    assert meta["offsets"].shape == (n, 2) and list(meta["target"]) == [a, b] and (out / "full" / "golong_docmath.d1.meta.npz").exists()
    assert not list((out / "full").glob("golong_docmath.d0.*"))
    # the reduced arrays, recounted from the full release points
    task = np.load(out / "golong_mrcr.npz")
    kept, age = dumped == len(ends), np.minimum(np.floor(np.log2(np.maximum((n - 1 - np.arange(n)) // 8, 0.5))).astype(int) + 1, 12)
    assert list(task["ids"]) == ["2needle_00000"] and task["age_written"][0].sum() == n and np.array_equal(task["never"][0], kept.sum(-1))
    for k in range(13):
        assert task["age_written"][0, k] == (age == k).sum() and np.array_equal(task["age_held"][0, :, :, k], kept[:, :, age == k].sum(-1))
    assert np.array_equal(task["survived"][0].sum(-1) + task["never"][0], np.full((2, 2), n))
    written = np.searchsorted(np.asarray(ends), np.arange(n), side="right")
    assert task["survived"][0, :, :, 0].sum() == ((dumped == written) & ~kept).sum()
    assert task["observed"][0].sum() == len(ends) and task["observed"][0, -1] == 1
    # the last time bin is the prompt's end: what is held from each 64th of the prompt, over layers and heads
    origin = np.arange(n) * 64 // n
    assert np.allclose(task["occupancy"][0, -1], [kept[:, :, origin == o].sum() for o in range(64)])
    assert np.allclose(task["head_occupancy"].sum((0, 1)) * n, task["occupancy"][0], atol=1e-3)
    assert np.load(out / "golong_docmath.npz")["occupancy"].shape == (3, 64, 64)
