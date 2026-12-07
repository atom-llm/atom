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
"""Qwen3 resume: `auto` takes the newest COMPLETE checkpoint, under the full and the
FSDP sharded layout, a missing or partial one never becomes a silent fresh start,
and dataset prep (one process) is not asked to validate a multi-rank checkpoint."""

import json

import pytest
import yaml

import models.qwen3.train as qwen3_train
from models.qwen3.train import resolve_checkpoint

LAYOUTS = {
    "full": ("pytorch_model.bin", "optimizer.bin"),
    "sharded": ("pytorch_model_fsdp_0/.metadata", "optimizer_0/.metadata"),
}


def _complete(path, world_size=2, layout="full"):
    path.mkdir(parents=True)
    names = ["training_args.bin", "scheduler.pt", *LAYOUTS[layout]]
    names += [f"rng_state_{rank}.pth" for rank in range(world_size)] if world_size > 1 else ["rng_state.pth"]
    for name in names:
        (path / name).parent.mkdir(exist_ok=True)
        (path / name).write_bytes(b"x")
    (path / "trainer_state.json").write_text(json.dumps({"global_step": int(path.name.split("-")[1])}))


def _auto(output_dir):
    return {"hf_trainer": {"resume_from_checkpoint": "auto", "output_dir": str(output_dir)}}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_auto_skips_an_incomplete_newest_checkpoint(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("WORLD_SIZE", "2")
    _complete(tmp_path / "checkpoint-100", layout=layout)
    _complete(tmp_path / "checkpoint-200", layout=layout)
    assert resolve_checkpoint(_auto(tmp_path)) == str(tmp_path / "checkpoint-200")
    # a crash while saving: the model written, the trainer state never reached
    (tmp_path / "checkpoint-200" / "trainer_state.json").unlink()
    assert resolve_checkpoint(_auto(tmp_path)) == str(tmp_path / "checkpoint-100")


def test_a_sharded_checkpoint_without_its_metadata_is_incomplete(tmp_path, monkeypatch):
    """The sharded writer finishes with .metadata: shards without it are a crash."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    _complete(tmp_path / "checkpoint-100", layout="sharded")
    _complete(tmp_path / "checkpoint-200", layout="sharded")
    (tmp_path / "checkpoint-200" / "pytorch_model_fsdp_0" / ".metadata").unlink()
    assert resolve_checkpoint(_auto(tmp_path)) == str(tmp_path / "checkpoint-100")


def test_auto_starts_fresh_only_when_there_are_no_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert resolve_checkpoint(_auto(tmp_path)) is None
    (tmp_path / "checkpoint-100").mkdir()
    with pytest.raises(ValueError, match="refusing fresh start"):
        resolve_checkpoint(_auto(tmp_path))


def test_an_explicit_checkpoint_must_be_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    path = tmp_path / "checkpoint-100"
    cfg = {"hf_trainer": {"resume_from_checkpoint": str(path)}}
    with pytest.raises(ValueError, match="Cannot resume checkpoint"):
        resolve_checkpoint(cfg)  # missing
    _complete(path)
    assert resolve_checkpoint(cfg) == str(path)
    (path / "pytorch_model.bin").unlink()
    with pytest.raises(ValueError, match="missing model state"):
        resolve_checkpoint(cfg)


def test_a_changed_rank_count_is_refused(tmp_path, monkeypatch):
    _complete(tmp_path / "checkpoint-100", world_size=4)
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert resolve_checkpoint(_auto(tmp_path)) == str(tmp_path / "checkpoint-100")
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="refusing fresh start"):
        resolve_checkpoint(_auto(tmp_path))


def test_dataset_prep_does_not_validate_the_checkpoint(tmp_path, monkeypatch):
    """The RL loop prepares each iteration's dataset in one process, beside
    checkpoints written by every rank."""
    class Stop(Exception):
        pass

    def fail(_cfg):
        raise AssertionError("dataset prep must not validate a checkpoint")

    def stop(*_args, **_kwargs):
        raise Stop

    monkeypatch.setattr(qwen3_train, "resolve_checkpoint", fail)
    monkeypatch.setattr(qwen3_train, "get_tokenizer", stop)  # the first step after the resume decision that needs a Hub
    cfg = yaml.safe_load(open("configs/qwen3_4b_mw_c32768_cr4_gate.yaml"))
    cfg["hf_trainer"].update(output_dir=str(tmp_path / "out"), report_to=[], fsdp="", fsdp_config=None)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("sys.argv", ["train", "--config", str(path), "--prepare-dataset-only"])
    with pytest.raises(Stop):
        qwen3_train.main()
