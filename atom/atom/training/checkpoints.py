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
"""Which trainer checkpoint a run resumes from, without silently resetting it."""

import json
import os
import re
from pathlib import Path

from atom.logging import get_logger

logger = get_logger("Checkpoints")

# full state dict, or the FSDP sharded layout (a directory whose .metadata is written last)
_MODEL_STATE = ("pytorch_model.bin", "pytorch_model_fsdp_0/.metadata")
_OPTIMIZER_STATE = ("optimizer.pt", "optimizer.bin", "optimizer_0.bin", "optimizer_0/.metadata")


def resolve_checkpoint(cfg: dict) -> str | None:
    """Resolve a complete training checkpoint without silently resetting a run.

    This validates the small-file/file-presence contract, not model tensor
    contents.
    """
    resume = cfg["hf_trainer"].get("resume_from_checkpoint")
    if resume is None or resume is False:
        return None
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be positive")
    if resume == "auto":
        output_dir = Path(cfg["hf_trainer"]["output_dir"])
        checkpoints = sorted(
            (p for p in output_dir.glob("checkpoint-*")
             if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)),
            key=lambda p: int(p.name.split("-")[1]),
            reverse=True,
        )
        rejected = []
        for checkpoint in checkpoints:
            problems = checkpoint_problems(checkpoint, world_size)
            if not problems:
                logger.info(f"Auto-detected latest complete checkpoint: {checkpoint}")
                return str(checkpoint)
            rejected.append({"checkpoint": str(checkpoint), "problems": problems})
            logger.warning(f"Ignoring incomplete checkpoint: {checkpoint}: {problems}")
        if rejected:
            raise ValueError(f"No complete checkpoint available; refusing fresh start: {rejected[:5]}")
        logger.info("No checkpoints found, starting fresh.")
        return None
    if not isinstance(resume, (str, os.PathLike)) or not str(resume):
        raise ValueError("resume_from_checkpoint must be null, 'auto', or a checkpoint directory")
    problems = checkpoint_problems(Path(resume), world_size)
    if problems:
        raise ValueError(f"Cannot resume checkpoint {resume}: {problems}")
    return str(resume)


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def checkpoint_problems(path: Path, world_size: int) -> list[str]:
    """Report all missing restart prerequisites without loading large weights."""
    if not path.is_dir():
        return ["checkpoint directory is missing"]
    required = ["trainer_state.json", "training_args.bin", "scheduler.pt"]
    required += (["rng_state.pth"] if world_size == 1
                 else [f"rng_state_{rank}.pth" for rank in range(world_size)])
    problems = [f"missing or empty {name}" for name in required if not _present(path / name)]
    if not any(_present(path / name) for name in _MODEL_STATE):
        problems.append("missing model state")
    if not any(_present(path / name) for name in _OPTIMIZER_STATE):
        problems.append("missing optimizer state")
    try:
        state = json.loads((path / "trainer_state.json").read_text())
        step = state["global_step"]
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            problems.append("invalid trainer global_step")
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and step != int(match.group(1)):
            problems.append("checkpoint directory/trainer step mismatch")
    except (OSError, ValueError, KeyError, TypeError):
        problems.append("unreadable trainer_state.json")
    # A changed topology changes the process/microstep-indexed gate noise.
    saved_ranks = {int(m.group(1)) for p in path.glob("rng_state_*.pth")
                   if (m := re.fullmatch(r"rng_state_(\d+)\.pth", p.name))}
    if saved_ranks and saved_ranks != set(range(world_size)):
        problems.append("RNG rank topology differs from WORLD_SIZE")
    return problems
