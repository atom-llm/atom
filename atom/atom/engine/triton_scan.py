# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention page table in Triton (atom.engine.decode.page_table's contract):
each row's slot ids in queue order, read up to its length on the device, so one
launch serves any lengths and is safe to capture. One program per (row, tile of
TILE queue entries)."""

import torch
import triton
import triton.language as tl

TILE = 4096  # queue entries a program reads at once


@triton.jit
def _page_table_kernel(lists_ptr, table_ptr, table_stride, lengths_ptr, heads_ptr, rows_ptr, out_ptr, out_stride, sink,
                       cols, PAGE: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(rows_ptr + i).to(tl.int64)
    length = tl.load(lengths_ptr + row)
    head = tl.load(heads_ptr + row)
    entry = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = entry < length
    at = (head + entry) % (cols * PAGE)
    page = tl.load(table_ptr + row * table_stride + at // PAGE, mask=valid, other=0).to(tl.int64)
    slot = tl.load(lists_ptr + page * PAGE + at % PAGE, mask=valid, other=0)
    tl.store(out_ptr + i * out_stride + entry, slot, mask=valid)
    if (tl.program_id(1) == 0) & (length == 0):
        tl.store(out_ptr + i * out_stride, sink)


def page_table_triton(pool, table, lengths, heads, rows, out):
    """atom.engine.decode.page_table's contract (rows in no group), each row read up to
    its length on the device: one launch for any lengths, safe to capture."""
    assert out.dtype == torch.int32 and out.stride(1) == 1 and heads.dtype == torch.int32
    grid = (rows.numel(), triton.cdiv(out.size(1), TILE))
    _page_table_kernel[grid](pool.lists, table, table.stride(0), lengths, heads, rows, out, out.stride(0),
                             pool.slots.sink, table.size(1), PAGE=pool.page_size, TILE=TILE, num_warps=8)
