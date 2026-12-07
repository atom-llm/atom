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

"""Group extend micro-steps without changing an optimizer step's examples."""

from itertools import islice

from accelerate.data_loader import SeedableRandomSampler
from torch.utils.data import Sampler


class OptimizerStepLengthSampler(Sampler):
    """Sort each global optimizer batch, before Accelerate shards it by rank.

    Adjacent rows run together across ranks. Sorting *within* the original
    optimizer batch reduces the sum of per-micro-step maximum lengths without
    changing its examples, source mixture, or sample/step-keyed gate noise.
    With an incomplete final batch, keep both it and the first batch in their
    original order: Accelerate pads the tail with examples from that first
    batch. Epoch seeding matches its default random sampler.
    """

    def __init__(self, lengths, global_batch_size: int, seed: int):
        if global_batch_size < 1:
            raise ValueError("global_batch_size must be positive")
        self.lengths = lengths
        self.global_batch_size = global_batch_size
        self.base = SeedableRandomSampler(lengths, data_seed=seed)

    def __len__(self):
        return len(self.lengths)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __iter__(self):
        indices = iter(self.base)
        preserve_head = len(self) % self.global_batch_size != 0
        while block := list(islice(indices, self.global_batch_size)):
            if len(block) == self.global_batch_size and not preserve_head:
                block.sort(key=self.lengths.__getitem__)
            preserve_head = False
            yield from block


class GroupLengthSampler(Sampler):
    """Rows in file order, group by group (``group`` consecutive rows share a
    prompt), the groups of each global optimizer batch sorted by their first
    supervised position (the prompt length): Accelerate then hands adjacent
    groups to the ranks, so the prefixes encoded concurrently have similar
    lengths. Deterministic (no epoch randomness: one optimizer step per
    iteration)."""

    def __init__(self, starts, group: int, global_batch_size: int):
        if group < 1 or global_batch_size < group or global_batch_size % group:
            raise ValueError((group, global_batch_size))
        if len(starts) % group:
            raise ValueError(f"{len(starts)} rows are not whole groups of {group}")
        self.starts, self.group, self.global_batch_size = starts, group, global_batch_size
        self.kept = list(range(0, len(starts), group))
        if len(starts) % global_batch_size:
            raise ValueError(f"{len(starts) // group} groups of {group} are not whole batches of {global_batch_size}")

    def __len__(self):
        return len(self.kept) * self.group

    def set_epoch(self, epoch):
        pass

    def __iter__(self):
        per_step = self.global_batch_size // self.group
        for b in range(0, len(self.kept), per_step):
            for g in sorted(self.kept[b : b + per_step], key=self.starts.__getitem__):
                yield from range(g, g + self.group)


def dataset_lengths(dataset):
    """Read Arrow list offsets instead of materialising all token arrays."""
    import pyarrow.compute as pc

    if hasattr(dataset, "data") and "input_ids" in dataset.column_names:
        # Dataset.select/shuffle may keep an index mapping into the Arrow table.
        lengths = pc.list_value_length(dataset.data.column("input_ids"))
        if dataset._indices is not None:
            lengths = pc.take(lengths, dataset._indices.column(0))
        return lengths.to_pylist()
    return [len(dataset[i]["input_ids"]) for i in range(len(dataset))]


def dataset_supervised_starts(dataset):
    """Each row's first supervised position (its distill_mask; the row length without one)."""
    import numpy as np

    def first(mask):
        hit = np.flatnonzero(mask)
        return int(hit[0]) if hit.size else len(mask)

    if hasattr(dataset, "data") and "distill_mask" in dataset.column_names:
        import pyarrow.compute as pc

        column = dataset.data.column("distill_mask")
        if dataset._indices is not None:
            column = pc.take(column, dataset._indices.column(0))
        starts = []
        for chunk in column.chunks:
            offsets, flat = chunk.offsets.to_numpy(), chunk.values.to_numpy(zero_copy_only=False)
            starts.extend(first(flat[a:b]) for a, b in zip(offsets[:-1], offsets[1:]))
        return starts
    return [first(np.asarray(dataset[i]["distill_mask"])) for i in range(len(dataset))]
