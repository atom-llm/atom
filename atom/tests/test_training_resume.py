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

"""Replay the ordinary (distillation) Trainer path after a checkpoint.

CPU coverage of data order, eviction microstep seeds and optimizer/RNG restoration;
this does not certify CUDA kernels or FSDP checkpoint restoration.
"""

from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from torch.utils.data import DataLoader, RandomSampler
from transformers import TrainerCallback, TrainingArguments

from atom.training.engine import AtomTrainerState, ModifiedTrainer, get_dms_noise


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("checkpoint", [34, 170, 204])
def test_default_sampler_resume_preserves_rank_and_microbatch(ranks, checkpoint):
    dataset = list(range(4400))
    skip = checkpoint * (8 // ranks)
    for rank in range(ranks):
        def loader():
            torch.manual_seed(42)
            # Model setup may consume RNG before the loader is constructed.
            torch.rand(17)
            return prepare_data_loader(
                DataLoader(dataset, batch_size=1, sampler=RandomSampler(dataset)),
                num_processes=ranks, process_index=rank, split_batches=False,
                use_seedable_sampler=True, data_seed=None,
            )

        continuous = loader()
        continuous.set_epoch(0)
        expected = [row.item() for row in continuous][skip:]
        resumed = skip_first_batches(loader(), skip)
        resumed.set_epoch(0)
        assert [row.item() for row in resumed] == expected


class ReplayModel(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25))
        self.state = state
        self.trace = []

    def forward(self, input_ids, labels=None):
        state = self.state
        aux = SimpleNamespace(process_index=state.process_index,
                              grad_acc_step=state.grad_acc_step,
                              current_step=state.step, kv_cache_shape=(1, 1, 4))
        noise = get_dms_noise(torch.distributions.Gumbel(0.0, 1.0),
                              torch.device("cpu"), aux)
        # Also exercise checkpoint restoration of ordinary torch RNG.
        draw = torch.rand(())
        loss = (self.weight * input_ids.float().mean() / 100 - draw - noise.float().mean()).square()
        self.trace.append((state.step, state.grad_acc_step, input_ids.tolist(),
                           noise.tolist(), draw.item(), loss.detach().item()))
        return {"loss": loss}


class StopAfterSave(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if state.global_step == 3:
            control.should_training_stop = True


@pytest.mark.parametrize("accumulation", [2, 4])
def test_trainer_resume_replays_inputs_noise_loss_and_adam(tmp_path, accumulation):
    dataset = [{"input_ids": [i + 1], "labels": [0]} for i in range(64)]

    def make(name):
        state = AtomTrainerState()
        model = ReplayModel(state)
        args = TrainingArguments(
            output_dir=str(tmp_path / name), use_cpu=True, seed=42,
            per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
            max_steps=6, save_steps=3, learning_rate=0.01,
            lr_scheduler_type="constant", report_to=[], disable_tqdm=True,
            dataloader_pin_memory=False, logging_strategy="no",
        )
        trainer = ModifiedTrainer(trainer_state=state, model=model, args=args,
                                  train_dataset=dataset)
        state.set_trainer(trainer)
        return trainer, model

    full, full_model = make("full")
    full.train()
    first, first_model = make("split")
    first.add_callback(StopAfterSave())
    first.train()
    assert first.state.global_step == 3
    checkpoint = tmp_path / "split" / "checkpoint-3"
    for name in ("pytorch_model.bin", "optimizer.pt", "scheduler.pt",
                 "rng_state.pth", "trainer_state.json"):
        assert (checkpoint / name).is_file()
    resumed, resumed_model = make("split")
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert first_model.trace + resumed_model.trace == full_model.trace
    torch.testing.assert_close(resumed_model.weight, full_model.weight, rtol=0, atol=0)
    expected = full.optimizer.state_dict()
    actual = resumed.optimizer.state_dict()
    assert actual["param_groups"] == expected["param_groups"]
    for parameter, values in expected["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(actual["state"][parameter][key], value, rtol=0, atol=0)
