# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine-independent multi-window memory: one pool of token slots and list
pages shared by every layer and the per-step operations on it, in plain torch
(no HF cache classes), for inference engines to call from their attention
backends."""

from atom.engine.decode import append_rows, decode_step, fork_rows, free_rows
from atom.engine.pool import PagePool
from atom.engine.prefill import prefill_chunk
from atom.engine.state import gate_only_log_retention

__all__ = ["PagePool", "append_rows", "decode_step", "fork_rows", "free_rows", "gate_only_log_retention", "prefill_chunk"]
