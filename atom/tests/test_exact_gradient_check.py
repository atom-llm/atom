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
"""scripts/exact_gradient_check.py on the tiny models: its step runner and
comparison find the dense exact gradient equal to the one-chunk gradient and
the detached carry different, and the mw in-graph reference it builds equal
to the exact step."""

import copy
import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.chunked_training import ChunkedTrainingConfig
from atom.training.engine import attach_extend_lora
from models.qwen3.modeling_qwen3_atom import Qwen3ForCausalLMAtom
from helpers import _eager
from helpers import _tiny_qwen_config
from test_exact_carry_gradient_mw import BASES, EVERY_ROW

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "exact_gradient_check.py"
_spec = importlib.util.spec_from_file_location("exact_gradient_check", SCRIPT)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

L = 16
TOKENIZER = SimpleNamespace(eos_token_id=2)
DENSE_SCHEDULE = lambda _step: (0.0, 1.0)


@pytest.fixture(autouse=True)
def _eager_attention(monkeypatch):
    _eager(monkeypatch)


def _batch(first_target, valid=L):
    ids = torch.randint(3, 32, (1, L), generator=torch.Generator().manual_seed(5))
    attention = torch.zeros(1, L, dtype=torch.bool)
    attention[0, :valid] = True
    distill = torch.zeros(1, L, dtype=torch.bool)
    distill[0, first_target:] = True
    return {"input_ids": ids, "attention_mask": attention, "dms_sample_id": torch.tensor([7]),
            "distill_mask": distill & attention, "dms_ce_normalizer": torch.tensor([1.0])}


def _dense(chunk_size, exact):
    return ChunkedTrainingConfig(chunk_size=chunk_size, bucket_size=4, lora_rank=2, lora_alpha=4, force_dense=True,
                                 attention_impl="plain", loss_on_assistant_only=True, exact_carry_gradient=exact)


def test_the_dense_trio_separates_the_exact_from_the_detached_carry():
    torch.manual_seed(3)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), _dense(4, True)).train()
    check.set_lora_b(student, 0.2)
    batch = check.with_mask(_batch(first_target=1), check.end_mask(_batch(first_target=1), 3))
    assert batch["distill_mask"].sum() == 3 and "dms_ce_normalizer" not in batch
    steps = {name: check.run_step(student, config, DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=2, autocast=False)
             for name, config in (("full", _dense(L, False)), ("exact", _dense(4, True)), ("plain", _dense(4, False)))}
    exact = check.compare(steps["exact"].grads, steps["full"].grads)
    plain = check.compare(steps["plain"].grads, steps["full"].grads)
    assert exact["all"]["cos"] > 1 - 1e-7 and exact["all"]["gap"] < 1e-3, exact["all"]
    assert abs(exact["all"]["ratio"] - 1) < 1e-3
    assert plain["all"]["cos"] < 1 - 1e-4, plain["all"]
    assert steps["exact"].loss == pytest.approx(steps["full"].loss, rel=1e-5)
    assert steps["exact"].logs["dms_exact_kv_mismatch"] == 0 and "dms_exact_kv_mismatch" not in steps["plain"].logs
    assert {"lora_A", "lora_B", "norm", "all"} <= set(exact)
    assert len(steps["exact"].backward) == 4 and len(steps["full"].backward) == 1
    assert check.family("base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight") == "lora_B"
    assert check.family("base_model.model.model.layers.0.input_layernorm.weight") == "norm"
    assert check.result_line("gradcheck", ctx=16, cos=exact["all"]["cos"], backward_gib=[0.5]).startswith(
        "RESULT gradcheck ctx=16 cos=")


def test_bf16_training_runs_the_student_in_the_trainer_precision():
    # FSDP's mixed precision computes with bf16 parameters and buffers (the fp32 masters sharded) under
    # autocast; autocast over fp32 parameters is another model (fp32 norm weights promote q and k)
    torch.manual_seed(3)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), _dense(4, True)).train()
    check.set_lora_b(student, 0.2)
    floating = lambda: {t.dtype for t in [*student.parameters(), *student.buffers()] if t.is_floating_point()}
    assert check.trainer_precision(student, {"hf_trainer": {"bf16": False}}) is student
    assert floating() == {torch.float32}
    batch = _batch(first_target=1)
    fp32 = check.run_step(student, _dense(4, True), DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=1, autocast=False)
    check.trainer_precision(student, {"hf_trainer": {"bf16": True}})
    assert floating() == {torch.bfloat16}
    inv_freq = [b for n, b in student.named_buffers() if n.endswith("inv_freq")]
    assert inv_freq and all(b.dtype == torch.bfloat16 for b in inv_freq)  # buffers as FSDP1's buffer_dtype
    step = check.run_step(student, _dense(4, True), DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=1, autocast=True)
    assert step.loss == pytest.approx(fp32.loss, rel=1e-2)
    assert set(step.grads) == set(fp32.grads)
    assert all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in step.grads.values())


def test_the_mw_in_graph_reference_equals_the_exact_step():
    config = ChunkedTrainingConfig(
        chunk_size=4, arm="mw", bucket_size=4, epsilon=0.3, lora_rank=2, lora_alpha=4, noise_impl="hash",
        multi_window_noise_scheme="shared_per_key", attention_impl="tiled", loss_on_assistant_only=True,
        exact_carry_gradient=True)
    student = attach_extend_lora(copy.deepcopy(BASES[1]), config).train()
    check.set_lora_b(student, 0.2)
    batch = _batch(first_target=1)
    exact = check.run_step(student, config, EVERY_ROW, TOKENIZER, [batch], accumulation=1, autocast=False)
    assert {"dms_memory_reads_prepass", "dms_exact_keep_mismatch", "dms_ever_carried_frac"} <= set(exact.logs)
    assert exact.logs["dms_exact_keep_mismatch"] == 0 and exact.logs["dms_exact_kv_mismatch"] == 0
    active = check.hinge_active(exact.logs, EVERY_ROW)
    assert active == 1.0
    reference = check.in_graph_grads(student, config, EVERY_ROW, TOKENIZER, batch, 1, False, active)
    stats = check.compare(exact.grads, reference)
    assert stats["all"]["cos"] > 1 - 1e-7 and stats["all"]["gap"] < 1e-3, stats["all"]
    assert {"scorer", "gate"} & set(stats), set(stats)
    truncated = check.run_step(student, dataclasses.replace(config, exact_carry_gradient=False), EVERY_ROW,
                               TOKENIZER, [batch], 1, False)
    assert check.compare(truncated.grads, reference)["all"]["cos"] < 1 - 1e-4


@pytest.mark.slow
def test_the_config_mode_compares_the_detached_carry_on_rollout_rows(tmp_path, monkeypatch):
    """A training config with rollout rows and targets: the exact and the
    detached-carry gradients on its first rows, from the start weights and
    from a trainer checkpoint."""
    pytest.importorskip("datasets")
    import json

    import numpy as np
    import yaml

    import atom.rollout_targets as rt
    import atom.training.data as data

    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen/Qwen3-8B tokenizer unavailable: {e}")
    monkeypatch.setattr(data, "_get_module_dir", lambda: tmp_path / "module")
    torch.manual_seed(3)
    tiny = _tiny_qwen_config()
    tiny.vocab_size = 151936  # the real tokenizer's pad id must be a valid row
    Qwen3ForCausalLMAtom(tiny).save_pretrained(tmp_path / "tiny")
    rows = [{"id": "a#0", "token_ids": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "completion_start": 8},
            {"id": "a#1", "token_ids": [5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18], "completion_start": 8}]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        n = len(r["token_ids"]) - r["completion_start"]
        rt.write_row(tmp_path / "targets", rt.row_key(r["token_ids"]), np.arange(r["completion_start"], len(r["token_ids"])),
                     np.full(n, -0.3, dtype=np.float32), 0.5 if r["id"].endswith("0") else -0.5)
    cfg = {
        "model": {"name": str(tmp_path / "tiny"), "dtype": "float32", "tokenizer_name": "Qwen/Qwen3-8B"},
        "dms": {"initial_cr": 1.0, "final_cr": 1.0, "final_step": 1, "window_size": 2},
        "chunked_training": {"enabled": True, "chunk_size": 4, "bucket_size": 4, "force_dense": True,
                             "attention_impl": "plain", "lora_rank": 2, "lora_alpha": 4, "loss_on_assistant_only": True,
                             "exact_carry_gradient": True, "trim_padding": True,
                             "policy_gradient_clip": [0.2, 0.28], "policy_gradient_temperature": 1.0},
        "data": {"blend": "RolloutRows:1.0", "rollout_rows": str(tmp_path / "rows.jsonl"),
                 "rollout_targets": str(tmp_path / "targets"), "train_samples": 2, "max_length": 16,
                 "one_per_window": True, "length_neutral_ce": True, "assistant_only_distill": True},
        "hf_trainer": {"output_dir": str(tmp_path / "out"), "per_device_train_batch_size": 1,
                       "gradient_accumulation_steps": 2, "max_steps": 1, "learning_rate": 1e-6, "report_to": [],
                       "use_cpu": True, "bf16": False, "save_strategy": "no",
                       "fsdp_config": {"activation_checkpointing": True,
                                       "transformer_layer_cls_to_wrap": ["Qwen3DecoderLayerAtom"]}},
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = SimpleNamespace(config=str(config), checkpoint=None, rows=2, row=0, out=str(tmp_path / "start.json"),
                           wandb_step=None, device="cpu")
    check.config_mode(args)
    start = json.loads((tmp_path / "start.json").read_text())
    assert start["rows"] == 2 and set(start["steps"]) == {"exact", "detached"}
    assert start["pairs"]["detached-vs-exact"]["all"]["cos"] < 1 - 1e-4

    # an iteration's config from the group step: the harness runs one row per
    # micro-step, so the same step
    grouped = {**cfg, "chunked_training": {**cfg["chunked_training"], "shared_prompt_groups": 2}}
    config.write_text(yaml.safe_dump(grouped))
    args.out = str(tmp_path / "grouped.json")
    check.config_mode(args)
    assert json.loads((tmp_path / "grouped.json").read_text())["pairs"] == start["pairs"]
    config.write_text(yaml.safe_dump(cfg))

    # a trainer checkpoint (the wrapper's state) with LoRA B away from zero
    exact = check.chunked_config(cfg)
    student, tokenizer = check.load_student(cfg, exact, "cpu")
    check.set_lora_b(student, 0.2)
    from atom.training.engine import ChunkedExtendModel

    wrapper = ChunkedExtendModel(student_model=student, trainer_state=check._trainer_state(), dms_schedule=DENSE_SCHEDULE,
                                 tokenizer=tokenizer, chunked_training_config=exact)
    (tmp_path / "checkpoint-2").mkdir()
    torch.save(wrapper.state_dict(), tmp_path / "checkpoint-2" / "pytorch_model.bin")
    args.checkpoint, args.out = str(tmp_path / "checkpoint-2"), str(tmp_path / "ckpt.json")
    check.config_mode(args)
    trained = json.loads((tmp_path / "ckpt.json").read_text())
    assert trained["checkpoint"] == args.checkpoint
    assert trained["steps"]["exact"]["loss"] != start["steps"]["exact"]["loss"]
    assert trained["pairs"]["detached-vs-exact"]["all"]["cos"] < 1 - 1e-4
    # both runs above went through the trainer's activation checkpointing on the decoder layers
    student, _ = check.load_student(cfg, exact, "cpu")
    layers = [type(m).__name__ for m in student.modules() if type(m).__name__ in ("Qwen3DecoderLayerAtom", "CheckpointWrapper")]
    check.apply_trainer_checkpointing(student, cfg)
    wrapped = [type(m).__name__ for m in student.modules() if type(m).__name__ == "CheckpointWrapper"]
    assert layers and len(wrapped) == len(layers)
    # the launchers run the script by path, where only the atom package is installed: the script
    # itself must make the models package importable (the test harness has the repo root on sys.path)
    import os
    import subprocess
    import sys
    probe = (f"import sys; sys.path[0] = {str(SCRIPT.parent)!r}; import runpy; "
             f"runpy.run_path({str(SCRIPT)!r}, run_name='probe'); import models.qwen3.modeling_qwen3_atom")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=env, check=True, timeout=300)


def test_the_same_graph_sweep_carry_takes_the_reverse_flags_without_copying():
    from atom.chunked_training import CarriedLayerState, same_graph_carry

    def state(with_bias):
        keys, values = torch.randn(1, 2, 4, 3), torch.randn(1, 2, 4, 3)
        return CarriedLayerState(
            keys=keys, values=values, validity=torch.ones(1, 2, 4, dtype=torch.bool),
            orig_pos=torch.arange(4).view(1, 1, 4).expand(1, 2, 4).clone(),
            log_retention=torch.zeros(1, 2, 4), log_retention_prev=torch.zeros(1, 2, 4),
            key_bias=torch.zeros(1, 2, 4) if with_bias else None,
            eval_log_retention=torch.zeros(1, 2, 4) if with_bias else None,
            eval_log_retention_prev=torch.zeros(1, 2, 4) if with_bias else None)

    stored = [state(True), state(False)]
    for dense in (False, True):
        same = same_graph_carry(stored, dense=dense)
        for s, w in zip(stored, same):
            assert w.grad_carry and w.orig_pos.dtype == torch.long
            for name in ("keys", "values"):
                t, u = getattr(s, name), getattr(w, name)
                assert u.requires_grad and u.data_ptr() == t.data_ptr() and u.dtype == t.dtype
            for name in ("log_retention", "log_retention_prev"):
                t, u = getattr(s, name), getattr(w, name)
                assert u.requires_grad != dense and u.data_ptr() == t.data_ptr()
            if dense:
                assert w.key_bias is None
            else:
                assert (w.key_bias is None) == (s.key_bias is None)
                assert s.key_bias is None or (w.key_bias.requires_grad and w.key_bias.data_ptr() == s.key_bias.data_ptr())
            assert w.scorer_accum is None and w.eval_log_retention is s.eval_log_retention
    with pytest.raises(AssertionError, match="never backpropagates"):
        same_graph_carry(stored, dense=True)[0].keys.sum().backward()
    # a carry stored flat (two heads, 3 and 1 valid slots): the layer's carry is the reverse pass's, the
    # chunk's keys and values behind the stored ones
    from atom.chunked_training import kv_placeholder
    validity = torch.tensor([[[True, True, True], [True, False, False]]])
    flat = (torch.randn(4, 3), torch.randn(4, 3))
    packed = [CarriedLayerState(
        keys=kv_placeholder(validity, flat[0]), values=kv_placeholder(validity, flat[1]), packed_kv=flat,
        validity=validity, orig_pos=torch.zeros(1, 2, 3, dtype=torch.long), log_retention=torch.zeros(1, 2, 3),
        log_retention_prev=torch.zeros(1, 2, 3))]
    chunk = (torch.randn(1, 2, 2, 3, requires_grad=True), torch.randn(1, 2, 2, 3, requires_grad=True))
    build = same_graph_carry(packed, dense=False, consume=True)[0]
    state = build(*chunk)
    assert packed == [None] and state.packed_kv is None and state.keys.stride() == (0, 0, 0, 0)
    for stored, own, read in zip(flat, chunk, state.with_chunk):
        assert read.requires_grad and torch.equal(read, torch.cat([stored, own.detach().reshape(4, 3)]))


def test_the_reproduction_checks_count_differing_elements():
    from atom.chunked_training import dense_carry_reproduction, exact_carry_reproduction

    keys, values = torch.randn(1, 2, 8, 3), torch.randn(1, 2, 8, 3)
    stored = SimpleNamespace(keys=keys, values=values)
    own = (keys[:, :, 4:8].clone(), values[:, :, 4:8].clone())
    n, m = dense_carry_reproduction([own], [stored], 4)
    assert int(n) == 0 and float(m) == 0.0
    own[0][0, 1, 2, 0] += 0.5
    n, m = dense_carry_reproduction([own], [stored], 4)
    assert int(n) == 1 and float(m) == pytest.approx(0.5)

    # a boundary over 2 carried + 4 own slots kept slots 1 (carried) and 4, 6 (own) into a capacity-4 carry,
    # its keys and values stored flat (the three valid slots)
    from atom.chunked_training import exact_carry_kept_new
    keep = torch.tensor([[[False, True, True, False, True, False]]])
    validity = torch.tensor([[[True, True, True, False]]])
    record = SimpleNamespace(keep=keep, validity=validity)
    own_keys, own_values = torch.randn(1, 1, 4, 3), torch.randn(1, 1, 4, 3)
    produced_keys = torch.stack([torch.randn(3), own_keys[0, 0, 0], own_keys[0, 0, 2]])
    produced_values = torch.stack([torch.randn(3), own_values[0, 0, 0], own_values[0, 0, 2]])
    kept = exact_carry_kept_new(record, (produced_keys, produced_values, None), 2)
    assert kept[0].shape == (2, 3) and kept[4].tolist() == [0, 2]  # the chunk's slots 0 and 2, nothing of the carry
    n, m = exact_carry_reproduction([(own_keys, own_values)], [kept])
    assert int(n) == 0 and float(m) == 0.0
    own_values[0, 0, 2, 1] += 0.25
    n, m = exact_carry_reproduction([(own_keys, own_values)], [kept])
    assert int(n) == 1 and float(m) == pytest.approx(0.25)


def test_the_first_step_raises_when_the_reverse_pass_does_not_reproduce_the_sweep(monkeypatch):
    import atom.training.engine as engine

    torch.manual_seed(3)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), _dense(4, True)).train()
    check.set_lora_b(student, 0.2)
    batch = _batch(first_target=1)
    step = check.run_step(student, _dense(4, True), DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=1, autocast=False)
    assert step.logs["dms_exact_kv_mismatch"] == 0
    monkeypatch.setattr(engine, "dense_carry_reproduction",
                        lambda own_kv, stored, chunk_start, per_layer: (
                            per_layer.extend([torch.tensor(0), torch.tensor(3)]), (torch.tensor(3), torch.tensor(1e-3)))[1])
    # three checked chunks (the ones whose gradient is injected), three elements each, named with
    # their lowest differing layer
    with pytest.raises(RuntimeError, match=r"9 elements differ, max \|difference\| 1\.000e-03.*3 of 3 compared chunks "
                                           r"differ on this rank: chunk 2 from layer 1 \(3 elements\); chunk 1 from layer 1"):
        check.run_step(student, _dense(4, True), DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=1, autocast=False)


def _group_rows(prefix_len, valid1, seed=5):
    """Two rows sharing their first prefix_len tokens, completions differing after; row 1 right-padded to valid1."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 32, (2, L), generator=gen)
    ids[1, :prefix_len] = ids[0, :prefix_len]
    attention = torch.ones(2, L, dtype=torch.bool)
    attention[1, valid1:] = False
    distill = torch.zeros(2, L, dtype=torch.bool)
    distill[:, prefix_len:] = True
    return {"input_ids": ids, "attention_mask": attention, "distill_mask": distill & attention,
            "dms_sample_id": torch.tensor([7, 8]), "dms_ce_normalizer": torch.tensor([1.0, 1.0])}


def _row_of(batch, r):
    return {k: v[r : r + 1] for k, v in batch.items()}


@pytest.mark.parametrize("prefix_len,valid1", [(8, 12), (8, 16), (3, 16), (3, 4)])
def test_the_shared_prompt_group_step_equals_the_mean_of_the_single_row_exact_steps(prefix_len, valid1):
    """A micro-batch of rows sharing a prompt, the prefix encoded once: its
    gradient is the mean of the rows' single-row exact gradients (prefix 8 =
    two shared chunks; prefix 3 = no whole shared chunk, the rows alone;
    valid 4 = a row inside one chunk while the batch spans four)."""
    torch.manual_seed(3)
    single = _dense(4, True)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), single).train()
    check.set_lora_b(student, 0.2)
    batch = _group_rows(prefix_len, valid1)
    singles = [check.run_step(student, single, DENSE_SCHEDULE, TOKENIZER, [_row_of(batch, r)], accumulation=1, autocast=False)
               for r in range(2)]
    mean = {k: (singles[0].grads[k] + singles[1].grads[k]) / 2 for k in singles[0].grads}
    grouped = check.run_step(student, dataclasses.replace(single, shared_prompt_groups=2), DENSE_SCHEDULE, TOKENIZER,
                             [batch], accumulation=1, autocast=False)
    assert set(grouped.grads) == set(mean)
    stats = check.compare(grouped.grads, mean)
    assert stats["all"]["cos"] > 1 - 1e-6 and abs(stats["all"]["ratio"] - 1) < 1e-4, stats["all"]
    assert grouped.loss == pytest.approx((singles[0].loss + singles[1].loss) / 2, rel=1e-5)
    assert grouped.logs["dms_exact_kv_mismatch"] == 0


def test_the_shared_prompt_group_step_runs_each_row_to_its_own_last_chunk():
    """A row's chunks after its own end are padding: the step sweeps and
    reverses each row to its last chunk (under FSDP the longest i-th row on any
    rank), not to the batch's."""
    torch.manual_seed(3)
    config = dataclasses.replace(_dense(4, True), shared_prompt_groups=2)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), config).train()
    calls = []
    handle = student.register_forward_pre_hook(lambda *_: calls.append(1))
    counts = []
    for valid1 in (16, 12, 8):
        calls.clear()
        check.run_step(student, config, DENSE_SCHEDULE, TOKENIZER, [_group_rows(5, valid1)], accumulation=1, autocast=False)
        counts.append(len(calls))
    handle.remove()
    # prefix 5 = one shared chunk of four: its sweep and reverse; a row ending in chunk e
    # then sweeps e - 1 and reverses e chunks (row 0 ends in chunk 3, row 1 in 3, 2, 1)
    assert counts == [2 + 5 + 5, 2 + 5 + 3, 2 + 5 + 1]


def test_the_shared_prompt_group_step_refuses_rows_with_different_prompts():
    torch.manual_seed(3)
    config = dataclasses.replace(_dense(4, True), shared_prompt_groups=2)
    student = attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), config).train()
    batch = _group_rows(8, 16)
    batch["input_ids"][1, 2] = (batch["input_ids"][1, 2] + 1) % 32 + 3
    with pytest.raises(AssertionError, match="share their prompt"):
        check.run_step(student, config, DENSE_SCHEDULE, TOKENIZER, [batch], accumulation=1, autocast=False)


def test_the_group_batch_builder_shares_the_prefix_and_rolls_the_tails():
    batch = {"input_ids": torch.arange(3, 19).view(1, L), "dms_sample_id": torch.tensor([2]),
             "dms_ce_normalizer": torch.tensor([0.5])}
    group = check.shared_prompt_group(batch, 3, 4)
    ids = group["input_ids"]
    assert ids.shape == (3, L) and bool((ids[:, :12] == ids[:1, :12]).all())
    assert ids[1, 12:].tolist() == [18, 15, 16, 17] and ids[2, 12:].tolist() == [17, 18, 15, 16]
    assert group["distill_mask"][:, 12:].all()
    assert not group["distill_mask"][:, :12].any() and group["dms_ce_normalizer"].tolist() == [0.5] * 3
    assert group["dms_sample_id"].tolist() == [6, 7, 8]
    grouped = check.run_step(attach_extend_lora(Qwen3ForCausalLMAtom(_tiny_qwen_config()), _dense(4, True)).train(),
                             dataclasses.replace(_dense(4, True), shared_prompt_groups=3), DENSE_SCHEDULE, TOKENIZER,
                             [group], accumulation=1, autocast=False)
    assert grouped.logs["dms_exact_kv_mismatch"] == 0


def test_the_mw_group_check_compares_the_group_step_with_the_rows_alone():
    """The check's mw group branch: the rows alone run with shared_prompt_groups
    set (their prompt keys on the group's noise), the group step equals their mean."""
    config = ChunkedTrainingConfig(
        chunk_size=4, arm="mw", bucket_size=4, epsilon=0.3, lora_rank=2, lora_alpha=4, noise_impl="hash",
        multi_window_noise_scheme="shared_per_key", attention_impl="tiled", loss_on_assistant_only=True,
        exact_carry_gradient=True, shared_prompt_groups=3)
    student = attach_extend_lora(copy.deepcopy(BASES[1]), config).train()
    check.set_lora_b(student, 0.2)
    group = check.shared_prompt_group(_batch(first_target=1), 3, 7)  # a prompt of 9 tokens: two shared chunks
    singles = [check.run_step(student, config, EVERY_ROW, TOKENIZER, [{k: v[r : r + 1] for k, v in group.items()}],
                              accumulation=1, autocast=False) for r in range(3)]
    mean = {k: sum(s.grads[k] for s in singles) / 3 for k in singles[0].grads}
    grouped = check.run_step(student, config, EVERY_ROW, TOKENIZER, [group], accumulation=1, autocast=False)
    stats = check.compare(grouped.grads, mean)
    assert stats["all"]["cos"] > 1 - 1e-7 and stats["all"]["gap"] < 1e-4, stats["all"]
    assert grouped.logs["dms_exact_kv_mismatch"] == 0 and grouped.logs["dms_exact_keep_mismatch"] == 0
