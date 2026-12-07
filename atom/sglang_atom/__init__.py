# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang plugin for multi-window (RefMem) and one-shot memory.

`core` maps SGLang's batches onto the engine (atom.engine) and holds the eviction
model maths; it imports no SGLang. `plugin`, `backend`, `allocator` and
`models` are the SGLang glue: `plugin.install()` registers the attention
backend, the no-op KV pool and the memory's token allocator, `plugin.server_args()` gives the forced server arguments, and
the `sglang_atom.models` package is SGLang's external model package
(SGLANG_EXTERNAL_MODEL_PACKAGE), imported in every SGLang process.
"""
