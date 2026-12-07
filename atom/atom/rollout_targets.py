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
"""Rollout targets for the policy-gradient extend stage.

A sidecar of the sampler's log-probabilities and the group-relative advantage
of a training row, keyed by the row's token content. Written by scripts/rl_rollout.py (one file
per row), read by the data collator (:class:`RolloutTargets`), consumed by the
chunked causal LM loss as the behaviour policy and the per-token advantage.

Conventions: ``positions`` are TARGET positions ``p`` of the row (the token
``ids[p]`` is predicted by the logits at ``p - 1``), the completion tokens;
``old_logp`` is the sampler's log-probability of ``ids[p]`` under the policy
that produced the row; ``advantage`` is the row's scalar advantage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

ROW_FILE_SUFFIX = ".npz"
MANIFEST = "manifest.jsonl"


def row_key(ids: Sequence[int]) -> str:
    """Content key of a training row: sha1 of its token ids as int32."""
    return hashlib.sha1(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


def supervised_positions(assistant_mask: Sequence[bool]) -> np.ndarray:
    """Target positions the assistant mask supervises (completion convention:
    the mask marks the target token; position 0 has no predecessor)."""
    mask = np.asarray(assistant_mask, dtype=bool)
    positions = np.flatnonzero(mask).astype(np.int32)
    return positions[positions >= 1]


def append_manifest(directory: Path, record: dict) -> None:
    with open(directory / MANIFEST, "a") as f:
        f.write(json.dumps(record) + "\n")


__all__ = ["RolloutTargets", "append_manifest", "row_key", "supervised_positions", "write_row"]


def write_row(directory: Path, key: str, positions: np.ndarray, old_logp: np.ndarray, advantage: float) -> Path:
    positions = np.asarray(positions, dtype=np.int32)
    old_logp = np.asarray(old_logp, dtype=np.float32)
    assert positions.ndim == 1 and old_logp.shape == positions.shape, (positions.shape, old_logp.shape)
    assert np.all(np.diff(positions) > 0), "positions must be strictly increasing"
    assert np.isfinite(old_logp).all() and np.isfinite(advantage), "non-finite rollout targets"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"{key}{ROW_FILE_SUFFIX}"
    tmp = directory / f".{key}.tmp{ROW_FILE_SUFFIX}"
    with open(tmp, "wb") as f:
        np.savez(f, positions=positions, old_logp=old_logp, advantage=np.float32(advantage))
    tmp.replace(final)
    return final


class RolloutTargets:
    """Reader over a directory of per-row files; ``lookup`` by the row's ids."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        assert self.directory.is_dir(), f"rollout targets directory missing: {self.directory}"
        self.keys = {p.name[: -len(ROW_FILE_SUFFIX)] for p in self.directory.glob(f"*{ROW_FILE_SUFFIX}") if not p.name.startswith(".")}
        assert self.keys, f"no rollout target rows under {self.directory}"

    def __len__(self) -> int:
        return len(self.keys)

    def has(self, ids: Sequence[int]) -> bool:
        return row_key(ids) in self.keys

    def lookup(self, ids: Sequence[int]) -> dict[str, np.ndarray]:
        key = row_key(ids)
        if key not in self.keys:
            raise KeyError(f"no rollout targets for a row of {len(ids)} tokens (key {key}) under {self.directory}")
        with np.load(self.directory / f"{key}{ROW_FILE_SUFFIX}") as z:
            row = {name: z[name] for name in ("positions", "old_logp", "advantage")}
        assert row["positions"].size == 0 or int(row["positions"].max()) < len(ids), "rollout positions beyond the row"
        return row

    def scatter(self, ids: Sequence[int], seq_len: int, left_pad: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-length [seq_len] sampler log-probs, the row's advantage at its
        completion positions, and a coverage mask for one padded row."""
        row = self.lookup(ids)
        old_logp = np.zeros(seq_len, dtype=np.float32)
        advantage = np.zeros(seq_len, dtype=np.float32)
        has = np.zeros(seq_len, dtype=bool)
        positions = row["positions"].astype(np.int64) + left_pad
        assert positions.size == 0 or int(positions.max()) < seq_len, (positions.max(), seq_len)
        old_logp[positions] = row["old_logp"]
        advantage[positions] = float(row["advantage"])
        has[positions] = True
        return old_logp, advantage, has
