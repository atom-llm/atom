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
"""The clipped policy-gradient chunked LM loss (atom.training.engine
.policy_gradient_token_loss via chunked_causal_lm_loss), the rollout-target
sidecar (atom.rollout_targets) and the collator's scatter of it."""

import numpy as np
import pytest
import torch

from atom import rollout_targets as rt
from atom.training.engine import DistillMaskCollator, chunked_causal_lm_loss

EOS = 31
CLIP = (0.2, 0.28)


def _sequence(seq_len=8, vocab=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, EOS, (1, seq_len), generator=g)
    attention = torch.ones(1, seq_len, dtype=torch.bool)
    target_mask = torch.zeros(1, seq_len, dtype=torch.bool)
    target_mask[0, 3:] = True
    logits = (torch.randn(1, seq_len, vocab, generator=g) * 3).requires_grad_(True)
    return ids, attention, target_mask, logits


def _current_logp(logits, ids):
    """The policy's own log-prob of every target position (index p predicted by p - 1)."""
    log_q = torch.log_softmax(logits.detach().float(), -1)
    logp = torch.zeros(ids.shape)
    logp[0, 1:] = log_q[0, :-1].gather(-1, ids[0, 1:, None]).squeeze(-1)
    return logp


def _targets(ids, target_mask, old_logp, advantage):
    has = target_mask.clone()
    adv = torch.where(target_mask, torch.full(ids.shape, float(advantage)), torch.zeros(ids.shape))
    return old_logp.masked_fill(~has, 0.0), adv, has


@pytest.mark.parametrize("advantage", [1.0, -2.0])
def test_on_policy_surrogate_is_the_advantage_weighted_reinforce_gradient(advantage):
    ids, attention, target_mask, logits = _sequence()
    hard, count, _ = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask)
    (hard_grad,) = torch.autograd.grad(hard, logits)
    old_logp, adv, has = _targets(ids, target_mask, _current_logp(logits, ids), advantage)
    stats = {}
    loss, count_pg, row = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask, stats=stats,
                                                 pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP)
    (pg_grad,) = torch.autograd.grad(loss, logits)
    # ratio 1 everywhere: loss = -A per token, gradient = A x the hard-label CE gradient
    assert count_pg == count
    assert torch.allclose(loss, torch.tensor(-advantage), atol=1e-5)
    assert torch.allclose(pg_grad, advantage * hard_grad, atol=1e-5)
    assert torch.allclose(stats["ratio_sum"], count.float(), atol=1e-4) and stats["clipped"] == 0
    assert torch.allclose(stats["mismatch_sum"], torch.tensor(0.0), atol=1e-4) and stats["tokens"] == count.float()
    assert stats["entropy_tokens"] == count.float()


def test_clipped_tokens_carry_no_gradient_and_count_as_clipped():
    ids, attention, target_mask, logits = _sequence(seed=3)
    current = _current_logp(logits, ids)
    # ratio 2 under a positive advantage, ratio 0.5 under a negative one: both outside the clip
    for shift, advantage in ((-np.log(2.0), 1.0), (np.log(2.0), -1.0)):
        old_logp, adv, has = _targets(ids, target_mask, current + shift, advantage)
        stats = {}
        loss, count, _ = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask, stats=stats,
                                                pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP)
        (grad,) = torch.autograd.grad(loss, logits)
        assert torch.allclose(grad, torch.zeros_like(grad))
        clipped_value = (1.0 + CLIP[1]) * advantage if advantage > 0 else (1.0 - CLIP[0]) * advantage
        assert torch.allclose(loss, torch.tensor(-clipped_value), atol=1e-5)
        assert stats["clipped"] == count.float() and torch.allclose(stats["mismatch_sum"], count.float() * abs(shift), atol=1e-3)


def test_inside_the_clip_the_ratio_scales_the_gradient():
    ids, attention, target_mask, logits = _sequence(seed=4)
    hard, _, _ = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask)
    (hard_grad,) = torch.autograd.grad(hard, logits)
    old_logp, adv, has = _targets(ids, target_mask, _current_logp(logits, ids) + np.log(1.0 / 1.1), 1.0)
    loss, _, _ = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask,
                                        pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP)
    (grad,) = torch.autograd.grad(loss, logits)
    assert torch.allclose(grad, 1.1 * hard_grad, atol=1e-5) and torch.allclose(loss, torch.tensor(-1.1), atol=1e-5)


def test_chunks_stitch_to_the_full_sequence_surrogate():
    ids, attention, target_mask, logits = _sequence(seed=5)
    old_logp, adv, has = _targets(ids, target_mask, _current_logp(logits, ids) + 0.1 * torch.randn(ids.shape, generator=torch.Generator().manual_seed(9)), 0.5)
    full, _, full_rows = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask,
                                                pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP)
    parts = [chunked_causal_lm_loss(logits[:, s : s + 4], ids, attention, s, EOS, target_mask=target_mask,
                                    pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP) for s in (0, 4)]
    assert torch.allclose(full, parts[0][0] + parts[1][0], atol=1e-5)
    assert torch.allclose(full_rows, parts[0][2] + parts[1][2], atol=1e-5)


def test_fail_closed_coverage_exclusivity_and_clip():
    ids, attention, target_mask, logits = _sequence(seed=6)
    old_logp, adv, has = _targets(ids, target_mask, _current_logp(logits, ids), 1.0)
    has[0, 5] = False
    with pytest.raises(RuntimeError, match="no rollout targets"):  # checked on the device (torch._assert_async)
        chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask,
                               pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP)
    has[0, 5] = True
    with pytest.raises(AssertionError, match="come together"):
        chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask,
                               pg_old_logp=old_logp, pg_advantage=adv, pg_has=has)


def test_row_files_roundtrip_scatter_and_missing_key(tmp_path):
    row = [5, 6, 7, 8, 9, 10]
    rt.write_row(tmp_path, rt.row_key(row), np.array([3, 4, 5]), np.array([-0.5, -0.7, -0.1]), -0.75)
    reader = rt.RolloutTargets(tmp_path)
    got = reader.lookup(row)
    assert got["positions"].tolist() == [3, 4, 5] and float(got["advantage"]) == -0.75
    old_logp, advantage, has = reader.scatter(row, seq_len=8, left_pad=1)
    assert has.tolist() == [False, False, False, False, True, True, True, False]
    assert np.allclose(old_logp[4:7], [-0.5, -0.7, -0.1]) and np.allclose(advantage[4:7], -0.75) and advantage[0] == 0
    assert rt.supervised_positions([False, True, True]).tolist() == [1, 2]
    with pytest.raises(KeyError):
        reader.lookup(row[:-1])
    with pytest.raises(AssertionError):
        rt.write_row(tmp_path, "bad", np.array([2, 1]), np.array([0.0, 0.0]), 0.0)


def test_collator_scatters_rollout_targets_after_right_padding(tmp_path):
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen/Qwen3-8B tokenizer unavailable: {e}")
    tokenizer.padding_side = "right"
    rows = [[11, 12, 13, 14, 15], [21, 22, 23]]
    rt.write_row(tmp_path, rt.row_key(rows[0]), np.array([2, 4]), np.array([-0.2, -0.5]), 1.5)
    rt.write_row(tmp_path, rt.row_key(rows[1]), np.array([1]), np.array([-0.1]), -0.5)
    collator = DistillMaskCollator(tokenizer=tokenizer, padding="max_length", max_length=6, return_tensors="pt",
                                   rollout_targets=rt.RolloutTargets(tmp_path))
    batch = collator([
        {"input_ids": rows[0], "attention_mask": [1] * 5, "distill_mask": [False, False, True, False, True]},
        {"input_ids": rows[1], "attention_mask": [1] * 3, "distill_mask": [False, True, False]},
    ])
    assert batch["dms_pg_has"].tolist() == [[False, False, True, False, True, False], [False, True, False, False, False, False]]
    assert torch.allclose(batch["dms_pg_old_logp"][0], torch.tensor([0, 0, -0.2, 0, -0.5, 0]))
    assert torch.allclose(batch["dms_pg_advantage"][0], torch.tensor([0, 0, 1.5, 0, 1.5, 0]))
    assert torch.allclose(batch["dms_pg_advantage"][1], torch.tensor([0, -0.5, 0, 0, 0, 0]))
    assert batch["distill_mask"].shape == (2, 6)


def test_the_policy_is_taken_at_the_sampling_temperature():
    ids, attention, target_mask, logits = _sequence(seed=7)
    temperature = 0.6
    scaled = (logits.detach() / temperature).requires_grad_(True)
    old_logp, adv, has = _targets(ids, target_mask, _current_logp(scaled, ids), 1.0)
    stats = {}
    loss, _, _ = chunked_causal_lm_loss(logits, ids, attention, 0, EOS, target_mask=target_mask, stats=stats,
                                        pg_old_logp=old_logp, pg_advantage=adv, pg_has=has, pg_clip=CLIP,
                                        pg_temperature=temperature)
    (grad,) = torch.autograd.grad(loss, logits)
    hard, _, _ = chunked_causal_lm_loss(scaled, ids, attention, 0, EOS, target_mask=target_mask)
    (hard_grad,) = torch.autograd.grad(hard, scaled)
    # ratio 1 against the tempered sampler, gradient through logits / T
    assert torch.allclose(stats["mismatch_sum"], torch.tensor(0.0), atol=1e-4)
    assert torch.allclose(grad, hard_grad / temperature, atol=1e-5)


def test_sampled_rows_tokenize_as_they_are(tmp_path, monkeypatch):
    pytest.importorskip("datasets")
    import json

    import atom.training.data as data

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen/Qwen3-8B tokenizer unavailable: {e}")
    rows = [{"id": "a#0", "token_ids": [5, 6, 7, 8, 9], "completion_start": 3},
            {"id": "a#1", "token_ids": [5, 6, 7, 11], "completion_start": 3}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(data, "_get_module_dir", lambda: tmp_path / "module")
    info = data.set_rollout_rows(str(path))
    configured = data.ConfiguredTokenizer(tokenizer=tokenizer, apply_chat_template_kwargs={"enable_thinking": True})
    data.configure_assistant_masking({"assistant_only_distill": True}, configured, {"per_device_train_batch_size": 1})
    blend = data.DataBlend([data.DataBlendElement(dataset=info, weight=1.0)], configured, train_samples=2,
                           concat_up_to=16, one_per_window=True, length_neutral_ce=True)
    items = [blend[i] for i in range(len(blend))]  # each read advances the source's iterator: read once
    got = {tuple(item["input_ids"].tolist()): item for item in items}
    assert set(got) == {(5, 6, 7, 8, 9), (5, 6, 7, 11)}
    assert got[(5, 6, 7, 8, 9)]["distill_mask"].tolist() == [False, False, False, True, True]
    # the normaliser is the mean completion length over the rows: (2 + 1) / 2
    assert float(got[(5, 6, 7, 11)]["dms_ce_normalizer"]) == pytest.approx(1.5)


def test_training_step_sums_chunk_statistics_and_log_derives_global_ratios(monkeypatch):
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    from transformers import Trainer

    from atom.chunked_training import ChunkedTrainingConfig
    from atom.training.engine import ChunkedExtendOutput, AtomTrainerState, ModifiedTrainer

    class FakeChunkModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.seen = []

        def forward(self, input_ids, sequence_input_ids, chunk_start, pg_has=None, **_kwargs):
            self.seen.append(pg_has is not None)
            loss = self.weight * 1.0
            zero = loss.detach() * 0.0
            final = chunk_start + input_ids.size(1) == sequence_input_ids.size(1)
            stats = {"ratio_sum": loss.detach().new_tensor(3.0), "clipped": loss.detach().new_tensor(1.0),
                     "mismatch_sum": loss.detach().new_tensor(0.3), "tokens": loss.detach().new_tensor(4.0)}
            return ChunkedExtendOutput(
                loss=loss, lm_loss=loss.detach(), dms_loss=zero, memory_reads_loss=zero,
                carried_states=None if final else ["carry"],
                dense_interactions=zero + 1.0, active_interactions=zero + 1.0, interaction_normalizer=1,
                boundary_closed_frac=None, boundary_selected=None, boundary_valid=None,
                target_positions=zero + 4.0, dms_target_frac=zero, dms_target_cr=zero + 1.0, eos_token_id=2,
                token_entropy_sum=zero + 2.0, token_entropy_tokens=zero + 4.0, policy_gradient_stats=stats,
            )

    class FakeAccelerator:
        distributed_type = SimpleNamespace(name="NO")

        @contextmanager
        def no_sync(self, _model):
            yield

        def backward(self, loss, **_kwargs):
            loss.backward()

    fake = SimpleNamespace(
        chunked_training_config=ChunkedTrainingConfig(chunk_size=4, bucket_size=4, force_dense=True,
                                                      loss_on_assistant_only=True, policy_gradient_clip=(0.2, 0.28)),
        optimizer=SimpleNamespace(), _prepare_inputs=lambda inputs: inputs,
        args=SimpleNamespace(optim="adamw_torch", n_gpu=1, torch_empty_cache_steps=None),
        accelerator=FakeAccelerator(), compute_loss_context_manager=lambda: nullcontext(),
        current_gradient_accumulation_steps=1, trainer_state=AtomTrainerState(), state=SimpleNamespace(global_step=0),
    )
    model = FakeChunkModel()
    ids = torch.arange(1, 9)[None]
    pg = torch.zeros(1, 8)
    ModifiedTrainer.training_step(fake, model, {
        "input_ids": ids, "attention_mask": torch.ones_like(ids, dtype=torch.bool), "dms_sample_id": torch.tensor([3]),
        "distill_mask": torch.ones_like(ids, dtype=torch.bool),
        "dms_pg_old_logp": pg, "dms_pg_advantage": pg, "dms_pg_has": torch.ones_like(ids, dtype=torch.bool),
    })
    assert model.seen == [True, True]
    logs = fake.trainer_state.logs
    assert logs["__sum_pg_tokens"] == 8.0 and logs["__sum_pg_clipped"] == 2.0
    assert logs["__sum_token_entropy"] == 4.0 and logs["__sum_token_entropy_tokens"] == 8.0

    captured = {}
    monkeypatch.setattr(Trainer, "log", lambda self, logs, start_time=None: captured.update(logs))
    trainer = object.__new__(ModifiedTrainer)
    trainer.trainer_state = SimpleNamespace(logs={name: float(v) for name, v in logs.items()})
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    ModifiedTrainer.log(trainer, {})
    assert captured["gl_pg_ratio_mean"] == pytest.approx(0.75)
    assert captured["gl_pg_clip_frac"] == pytest.approx(0.25)
    assert captured["gl_pg_logp_mismatch"] == pytest.approx(0.075)
    assert captured["gl_token_entropy"] == pytest.approx(0.5)
    assert not any(name.startswith("gl___sum_pg") for name in captured)


def test_each_iteration_resumes_and_trains_one_pass_over_its_own_rows(tmp_path):
    """The rollout loop runs one trainer process per iteration: resume the
    previous checkpoint, ignore_data_skip, max_steps = steps per iteration x
    (iteration + 1). Each iteration must train exactly one pass over its own
    rows, every row once, with the optimizer state carried."""
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments

    class Rows(Dataset):
        def __init__(self, ids):
            self.ids = ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            return {"row": self.ids[i]}

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.seen = []

        def forward(self, row):
            self.seen.extend(row.tolist())
            return {"loss": (self.weight * row.float()).sum()}

    def collate(features):
        return {"row": torch.tensor([f["row"] for f in features])}

    rows_per_iteration, batch = 8, 2
    steps = rows_per_iteration // batch
    seen = []
    for iteration in range(3):
        ids = list(range(100 * iteration, 100 * iteration + rows_per_iteration))
        model = Recorder()
        args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=batch, max_steps=steps * (iteration + 1),
                                 save_strategy="steps", save_steps=steps, save_total_limit=2, ignore_data_skip=True,
                                 learning_rate=1e-3, lr_scheduler_type="constant", warmup_steps=0, report_to=[],
                                 logging_steps=1, seed=42, data_seed=42, use_cpu=True, dataloader_num_workers=0)
        trainer = Trainer(model=model, args=args, train_dataset=Rows(ids), data_collator=collate)
        latest = None if iteration == 0 else str(tmp_path / f"checkpoint-{steps * iteration}")
        trainer.train(resume_from_checkpoint=latest)
        assert trainer.state.global_step == steps * (iteration + 1)
        assert sorted(model.seen) == ids, f"iteration {iteration} trained {model.seen}"
        seen.append(model.seen)
        # Adam's own step counter: restored moments count every earlier step
        assert float(trainer.optimizer.state_dict()["state"][0]["step"]) == steps * (iteration + 1)
    assert (tmp_path / f"checkpoint-{steps * 3}").is_dir()

