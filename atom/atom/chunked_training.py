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

"""Chunk-recurrent training over the self-compressed KV cache (extend stage).

This module holds the carried-state bookkeeping and the chunked twins of the
multi-window retention/reads math in atom/attention.py; the full-length path
is untouched.

Scope (extend stage, Qwen3 host): qk scorer only. Its key-side features ARE
the post-RoPE keys already carried as KV, so carried state needs no scorer
buffers beyond orig_pos + detached cumulative log-retention (idea-note
fact 3). Boundary-scorer raw-key carry is out of scope by decision.

Conventions shared with the full-length path:
window W, global crossing c decided at position j = orig_pos + c * W,
first applying to queries q >= orig_pos + (c + 1) * W. Chunks have length
chunk_len with chunk_len % W == 0 and global starts t * chunk_len, so every
decision position lands in exactly one chunk and each carried token makes
exactly chunk_len / W fresh decisions per chunk (until global validity ends).

Carried-token retention layout per chunk ("dense grid" of item 4): for a
carried token with orig_pos o entering the chunk at global start g,

    crossings_decided = ceil((g - o) / W)            # decided in past chunks
    grid[p, s, 0] = r_prev  (through crossing decided-2)   # detached carry
    grid[p, s, 1] = r_base  (through crossing decided-1)   # detached carry
    grid[p, s, m+2] = r_base + sum_{i<=m} logsigmoid(Z_i)  # in-graph

and a query q gathers grid index (q - o) // W - crossings_decided + 2.
TWO trailing pre-chunk values are needed, not one: a crossing decided at
j = o + cW only APPLIES from j + W, so when g - o is not a multiple of W the
chunk's first queries still read the SECOND-to-last decided crossing (the
last one has not applied yet). Tokens with g - o a multiple of W never read
slot 0; chunk-born tokens with a single decided crossing never read their
prev slot either -- both paddings are unread by construction.

The carry-UPDATE step between chunks (gather r_base/r_prev at each token's
last in-chunk-decided crossings, concatenate, select, then stable-pack) is
implemented by build_carry_candidates + compact_carried_state below.  The M5
engine loop must call those helpers rather than reimplement the conventions.

Gate noise (HashNoise): a chunk reads only the in-chunk block
[batch, kv_heads, chunk_len, num_new] and the carried gather
[batch, kv_heads, capacity, num_new] of the per-layer draws indexed by
(token position, global crossing); a splitmix64 hash of (sample seed, layer,
head, position, crossing) is evaluated at the read indices alone, so no
L x crossings tensor ever exists.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, fields

import torch
from torch.profiler import record_function
from torch.nn.attention.flex_attention import (
    create_block_mask,
    flex_attention,
)

from atom.core import _compile_unless_disabled

# Formulations of chunked_dms_attention:
#   plain  -- the full-carry control ONLY (force_dense: both retention buffers
#             are zero and gradient-free): one FlexAttention with a causal +
#             validity BlockMask and no score_mod, i.e. the flash-class kernel
#   tiled  -- one flash-class Triton kernel over concat(carried, chunk)
#             (atom/tiled_attention.py) with per-key bias tables: a slot's bias
#             changes at most once inside a block of <= W queries, so each
#             (query block, key) tile loads two table values and a threshold
#             per key instead of one bias per score. No BlockMask, no
#             torch.compile, the capacity is a runtime argument (no recompile
#             per bucket); padded query rows are zeros.
CHUNKED_ATTENTION_IMPLS = ("plain", "tiled")


def _profiled(name: str):
    """Name a function's calls in a torch.profiler trace ("chunked/<name>"),
    so a step profile attributes the recurrent bookkeeping around the
    attention kernel. Only a process started with a step profile requested
    (ATOM_TORCH_PROFILE_STEP, read by atom.extend_profile) wraps anything:
    every other run keeps the undecorated functions."""
    if not int(os.environ.get("ATOM_TORCH_PROFILE_STEP", "0") or 0):
        return lambda function: function

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with record_function(f"chunked/{name}"):
                return function(*args, **kwargs)

        return wrapper

    return decorate


# =============================================================================
# Carried state
# =============================================================================


def _check_scorer_accum(
    accum: torch.Tensor | None, accum_prev: torch.Tensor | None, keys: torch.Tensor
) -> None:
    assert (accum is None) == (accum_prev is None), "scorer accumulators come in pairs"
    for tensor in (accum, accum_prev):
        if tensor is not None:
            assert tensor.size() == keys.size(), (tensor.size(), keys.size())
            assert tensor.dtype == torch.float32, tensor.dtype
            assert not tensor.requires_grad, "scorer accumulators must be detached"


def _check_carry_extras(state, expected: tuple[int, int, int]) -> None:
    """The optional per-slot extras of a carry or its candidates: the
    key-side keep logit (in the dtype the forward produced it) and the
    evaluation rule's retention pair (fp32; both or neither), detached (the
    key-side keep logit keeps its graph in a grad_carry state)."""
    assert (state.eval_log_retention is None) == (state.eval_log_retention_prev is None)
    for name in ("key_bias", "eval_log_retention", "eval_log_retention_prev"):
        tensor = getattr(state, name)
        if tensor is None:
            continue
        assert tensor.size() == expected, (name, tensor.size(), expected)
        assert tensor.dtype == torch.float32 or (name == "key_bias" and tensor.is_floating_point()), (name, tensor.dtype)
        assert not tensor.requires_grad or (name == "key_bias" and state.grad_carry), (
            f"carried {name} must be detached"
        )


class _AccumulatingCarry(torch.autograd.Function):
    """Identity on a stored carry slice; its gradient is added in place to an
    accumulator slice (reverse recompute: the earlier tokens' dK / dV), or,
    ``accumulator`` a list of (packed accumulator, rows, source), row
    source[i] of a carry stored flat's to row rows[i] of each."""

    @staticmethod
    def forward(ctx, stored, accumulator, anchor):
        ctx.accumulator = accumulator
        return stored.view_as(stored)

    @staticmethod
    def backward(ctx, grad):
        assert ctx.accumulator is not None, "a same-graph sweep carry never backpropagates"
        if isinstance(ctx.accumulator, torch.Tensor):
            ctx.accumulator.add_(grad.to(ctx.accumulator.dtype))
        else:
            for accumulator, rows, source in ctx.accumulator:
                accumulator.index_add_(0, rows, grad[source].to(accumulator.dtype))
        return None, None, grad.new_zeros(())


class _CarryWithChunk(torch.autograd.Function):
    """A carry's keys (or values) stored flat with room for the chunk's,
    which were written behind them (exact_carry_leaves): the attention's
    keys, without a copy. The gradient goes whole to the carry's leaf, which
    reads its own rows, and the chunk's rows' to the chunk."""

    @staticmethod
    def forward(ctx, stored, chunk):
        ctx.shape = chunk.shape
        return stored.view_as(stored)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad[grad.size(0) - ctx.shape[0] * ctx.shape[1] :].reshape(ctx.shape).clone()


def packed_rows(validity: torch.Tensor) -> torch.Tensor:
    """[batch, kv_heads, capacity] int64: each valid slot's row in the packed
    layout (the valid slots in order, every head its own count), -1 elsewhere."""
    rows = validity.flatten().long().cumsum(0).view_as(validity) - 1
    return torch.where(validity, rows, torch.full_like(rows, -1))


def mask_slots(mask: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
    """mask.nonzero(as_tuple=True) of a mask with ``count`` true elements,
    a count the host already holds: the mask is not read back (on CUDA a
    nonzero or a boolean-mask index waits for the device), and
    tensor[mask_slots(mask, count)] is tensor[mask], in the same order."""
    flat = mask.flatten()
    torch._assert_async(flat.sum() == count, "a mask's count is not the host's")
    index = flat.new_zeros(count + 1, dtype=torch.long)
    # each true element at its rank, every false one at the spare last entry
    rank = torch.where(flat, flat.long().cumsum(0) - 1, count)
    index.scatter_(0, rank, torch.arange(flat.numel(), device=flat.device))
    index, slots = index[:count], []
    for size in reversed(mask.shape[1:]):
        index, slot = index // size, index % size
        slots.append(slot)
    return (index, *reversed(slots))


def reads_law_target(target_reads: float, lengths: torch.Tensor, anchor: int, exponent: float) -> torch.Tensor:
    """[rows] fp32: each row's target reads fraction (1 / its compression
    ratio) under ChunkedTrainingConfig's reads law; ``target_reads``: the
    schedule's, which a row of ``anchor`` tokens gets. A ratio never falls
    below 1 (a short row is not asked to read more than dense)."""
    target = torch.full(lengths.shape, target_reads, dtype=torch.float32, device=lengths.device)
    if exponent == 1.0:
        return target
    return (target * (lengths.float() / anchor) ** (exponent - 1.0)).clamp(max=1.0)


def same_graph_carry(stored: list, dense: bool, consume: bool = False) -> list:
    """The sweep's carry with the reverse pass's autograd flags and field set
    (reverse_recompute_carry / exact_carry_leaves) and no accumulators: the
    compiled retention functions then trace one graph for both passes (the
    projections run a graph per chunk shape), so the reverse reproduces the sweep bit for bit. Nothing is
    copied; the sweep never backpropagates through the anchor. ``consume``:
    each layer's carry comes as a function of the chunk's keys and values
    that takes its state out of ``stored`` when the model calls it (as the
    layer runs), so the stored carry is released layer by layer. A carry
    stored flat (CarriedLayerState.packed_kv) needs it: the layer's carry is
    then the reverse pass's, the chunk's keys and values written behind the
    stored ones (CarriedLayerState.with_chunk)."""
    anchor = torch.zeros((), device=stored[0].keys.device, requires_grad=True)
    wrap = lambda tensor: None if tensor is None else _AccumulatingCarry.apply(tensor, None, anchor)

    def wrapped(layer, *chunk_kv):
        state = stored[layer]
        if consume:
            stored[layer] = None
        flat = state.packed_kv is not None
        assert not flat or chunk_kv, "a carry stored flat is built by its layer (consume)"
        return CarriedLayerState(
            keys=state.keys if flat else wrap(state.keys),
            values=state.values if flat else wrap(state.values),
            with_chunk=tuple(
                wrap(torch.cat([kept, chunk.detach().flatten(0, 2)])) for kept, chunk in zip(state.packed_kv, chunk_kv)
            ) if flat else None,
            validity=state.validity,
            orig_pos=state.orig_pos.long(),
            log_retention=state.log_retention if dense else wrap(state.log_retention),
            log_retention_prev=state.log_retention_prev if dense else wrap(state.log_retention_prev),
            grad_carry=True,
            # the sweep's own statistics (evaluation-rule retention, scorer
            # accumulators) ride along untouched: the reverse pass carries
            # none and computes them in no-grad calls of their own
            scorer_accum=state.scorer_accum,
            scorer_accum_prev=state.scorer_accum_prev,
            eval_log_retention=state.eval_log_retention,
            eval_log_retention_prev=state.eval_log_retention_prev,
            **({} if dense else {"key_bias": wrap(state.key_bias)}),
        )

    return [functools.partial(wrapped, layer) if consume else wrapped(layer) for layer in range(len(stored))]


def dense_carry_reproduction(
    own_kv: list, stored: list, chunk_start: int, per_layer: list | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """(differing elements, max |difference|) between a chunk's recomputed
    keys and values and the slots the sweep stored for it (the exact carry
    gradient's contract: 0 when the reverse pass reproduces the sweep).
    ``per_layer``: takes every layer's count of differing elements."""
    count = max_abs = None
    for (own_keys, own_values), state in zip(own_kv, stored):
        end = chunk_start + own_keys.size(2)
        layer_count = None
        for own, kept in ((own_keys, state.keys), (own_values, state.values)):
            kept = kept[:, :, chunk_start:end]
            diff = (own.detach().float() - kept.float()).abs()
            n, m = (diff > 0).sum(), diff.max()
            layer_count = n if layer_count is None else layer_count + n
            max_abs = m if max_abs is None else torch.maximum(max_abs, m)
        count = layer_count if count is None else count + layer_count
        if per_layer is not None:
            per_layer.append(layer_count)
    return count, max_abs


def exact_carry_kept_new(record: ExactCarryRecord, produced: tuple, previous_capacity: int) -> tuple:
    """(keys, values, batch index, head index, chunk-local slot) of the tokens a
    boundary kept from its finishing chunk (produced: the carry it produced,
    its keys and values stored flat; previous_capacity: the carry that
    entered the chunk), gathered compactly so the check holds at most one
    chunk's keys and values, not the carry."""
    source = kept_source_slots(record.keep, record.validity.size(2))
    new = record.validity & (source >= previous_capacity)
    batch, head, _slot = new.nonzero(as_tuple=True)
    local = (source - previous_capacity)[new]
    rows = packed_rows(record.validity)[new]
    return produced[0][rows], produced[1][rows], batch, head, local


def exact_carry_reproduction(
    own_kv: list[tuple], kept: list[tuple], per_layer: list | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """(differing elements, max |difference|) between a chunk's recomputed
    keys and values at the slots its boundary kept (exact_carry_kept_new)
    and the ones the sweep produced; the mw form of dense_carry_reproduction."""
    count = max_abs = None
    for (own_keys, own_values), (kept_keys, kept_values, batch, head, local) in zip(own_kv, kept):
        layer_count = None
        for own, stored in ((own_keys, kept_keys), (own_values, kept_values)):
            diff = (own.detach()[batch, head, local].float() - stored.float()).abs()
            n, m = (diff > 0).sum(), diff.max() if diff.numel() else diff.new_zeros(())
            layer_count = n if layer_count is None else layer_count + n
            max_abs = m if max_abs is None else torch.maximum(max_abs, m)
        count = layer_count if count is None else count + layer_count
        if per_layer is not None:
            per_layer.append(layer_count)
    return count, max_abs


def exact_carry_difference(own: list[tuple], other: list[tuple], positions: list[torch.Tensor]) -> str:
    """One line on two sets of per-layer (keys, values) at the same slots
    (``positions``: each slot's position in its chunk): the differing elements,
    the largest difference and the magnitude of the value it sits on, and at
    the lowest differing layer its keys' and values' counts and the span of
    chunk positions that differ."""
    differing = elements = 0
    worst, lowest = (0.0, 0.0), None
    for layer, (pair, other_pair, position) in enumerate(zip(own, other, positions)):
        if any(a.shape != b.shape for a, b in zip(pair, other_pair)):
            return f"layer {layer} holds other slots ({tuple(pair[0].shape)} against {tuple(other_pair[0].shape)})"
        counts, slots = [], None
        for a, b in zip(pair, other_pair):
            diff = (a.detach().float() - b.detach().float()).abs()
            counts.append(int((diff > 0).sum()))
            elements += diff.numel()
            if counts[-1]:
                at = int(diff.argmax())
                if float(diff.flatten()[at]) > worst[0]:
                    worst = (float(diff.flatten()[at]), float(b.detach().float().flatten()[at].abs()))
                rows = (diff > 0).any(dim=-1)
                slots = rows if slots is None else slots | rows
        differing += sum(counts)
        if lowest is None and slots is not None:
            where = position[slots]
            lowest = (f"lowest layer {layer}: {counts[0]} key and {counts[1]} value elements, {int(slots.sum())} of "
                      f"{slots.numel()} slots, chunk positions {int(where.min())} to {int(where.max())}")
    if lowest is None:
        return f"identical ({elements} elements)"
    return (f"{differing} of {elements} elements differ, max |difference| {worst[0]:.3e} on a value of magnitude "
            f"{worst[1]:.3e}; {lowest}")


def reverse_recompute_carry(stored: list, grads: list, length: int) -> list:
    """The carry entering a chunk that starts at ``length`` (the first
    ``length`` slots of the stored dense carry, capped at its capacity), with
    keys and values whose gradient accumulates into ``grads``."""
    anchor = torch.zeros((), device=stored[0].keys.device, requires_grad=True)
    states = []
    for state, (d_keys, d_values) in zip(stored, grads):
        n = min(length, state.capacity)
        states.append(CarriedLayerState(
            keys=_AccumulatingCarry.apply(state.keys[:, :, :n], d_keys[:, :, :n], anchor),
            values=_AccumulatingCarry.apply(state.values[:, :, :n], d_values[:, :, :n], anchor),
            validity=state.validity[:, :, :n],
            orig_pos=state.orig_pos[:, :, :n],
            log_retention=state.log_retention[:, :, :n],
            log_retention_prev=state.log_retention_prev[:, :, :n],
            grad_carry=True,
        ))
    return states


def reverse_recompute_injection(own_kv: list, grads: list, chunk_start: int) -> torch.Tensor:
    """sum over layers of <own keys, dL/dkeys> + <own values, dL/dvalues>: its
    gradient is the later chunks' accumulated gradient of this chunk's keys
    and values, entering this chunk's graph."""
    total = None
    for (keys, values), (d_keys, d_values) in zip(own_kv, grads):
        end = chunk_start + keys.size(2)
        term = (keys.float() * d_keys[:, :, chunk_start:end]).sum() + (values.float() * d_values[:, :, chunk_start:end]).sum()
        total = term if total is None else total + term
    return total


def own_carry_slice(stored: list, start: int) -> list:
    """The tokens from slot ``start`` of a dense carry, as a carry of their
    own (a copy: the source buffer, which repeats the shared prefix, is
    dropped by the caller)."""
    states = []
    for state in stored:
        states.append(CarriedLayerState(
            keys=state.keys[:, :, start:].clone(),
            values=state.values[:, :, start:].clone(),
            validity=state.validity[:, :, start:].clone(),
            orig_pos=state.orig_pos[:, :, start:].clone(),
            log_retention=state.log_retention[:, :, start:].clone(),
            log_retention_prev=state.log_retention_prev[:, :, start:].clone(),
        ))
    return states


def reverse_recompute_carry_pair(
    shared: list, own: list | None, length: int, shared_grads: list | None, own_grads: list | None
) -> list:
    """The dense carry entering a completion chunk that starts at ``length``:
    the shared prefix carry (all its slots) followed by the first
    ``length - S`` slots of the row's own carry, S the prefix's length. Keys
    and values accumulate their gradient into the two accumulator lists
    (reverse pass) or, with None accumulators, take the reverse pass's
    autograd flags without accumulating (the same-graph sweep)."""
    anchor = torch.zeros((), device=shared[0].keys.device, requires_grad=True)
    prefix = shared[0].capacity
    n_own = length - prefix
    assert n_own >= 0, (length, prefix)
    states = []
    for layer, state in enumerate(shared):
        s_grads = None if shared_grads is None else shared_grads[layer]
        parts = [(state, slice(None), s_grads)]
        if n_own > 0:
            o_grads = None if own_grads is None else own_grads[layer]
            parts.append((own[layer], slice(0, n_own), o_grads))
        def wrapped(which):
            pieces = []
            for st, sl, grads in parts:
                tensor = getattr(st, which)[:, :, sl]
                acc = None if grads is None else grads[0 if which == "keys" else 1][:, :, sl]
                pieces.append(_AccumulatingCarry.apply(tensor, acc, anchor))
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
        def plain(which):
            pieces = [getattr(st, which)[:, :, sl] for st, sl, _ in parts]
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
        states.append(CarriedLayerState(
            keys=wrapped("keys"), values=wrapped("values"), validity=plain("validity"),
            orig_pos=plain("orig_pos"), log_retention=plain("log_retention"),
            log_retention_prev=plain("log_retention_prev"), grad_carry=True,
        ))
    return states


@dataclass
class CarriedLayerState:
    """Detached per-layer carry between chunks (trainer locals, never
    checkpointed -- idea-note item 2). Bucket-padded to a fixed capacity;
    validity masks the padding (item 5).

    keys/values: [batch, kv_heads, capacity, head_dim]   (post-RoPE keys)
    validity:    [batch, kv_heads, capacity] bool
    orig_pos:    [batch, kv_heads, capacity] long, global position; padding 0
    log_retention: [batch, kv_heads, capacity] fp32, cumulative through the
        last crossing decided before the current chunk; padding 0
    log_retention_prev: [batch, kv_heads, capacity] fp32, cumulative through
        the SECOND-to-last decided crossing (read by the chunk's first
        queries while the last decision has not yet applied; see module
        docstring); unread where fewer than two crossings are decided
    """

    keys: torch.Tensor
    values: torch.Tensor
    validity: torch.Tensor
    orig_pos: torch.Tensor
    log_retention: torch.Tensor
    log_retention_prev: torch.Tensor
    # Equivalence test (i) and the stop-grad-only ablation carry WITH the
    # graph to isolate the designed truncation from plumbing bugs; training
    # never sets this.
    grad_carry: bool = False
    # carried_scorer_grad only: (score_scale / tau) * sum_c sigmoid(-x_c) q_c
    # over the token's decided crossings through the last (scorer_accum) and
    # the second-to-last (scorer_accum_prev) one, [batch, kv_heads, capacity,
    # head_dim] fp32, detached. d log_retention / dF = scorer_accum k^T.
    scorer_accum: torch.Tensor | None = None
    scorer_accum_prev: torch.Tensor | None = None
    # multi_window_key_gate only: each token's key-side keep logit, fixed at
    # production, [batch, kv_heads, capacity] fp32, detached
    key_bias: torch.Tensor | None = None
    # memory-reads hinge only: the evaluation rule's cumulative log-retention
    # (no noise, the inference temperature) through the last and the
    # second-to-last decided crossing, [batch, kv_heads, capacity] fp32
    eval_log_retention: torch.Tensor | None = None
    eval_log_retention_prev: torch.Tensor | None = None
    # exact_carry_leaves, a carry stored flat with room for the chunk: the
    # (keys, values) leaves [rows, head_dim], the valid slots packed
    # (packed_rows: every head its own count), then the chunk's keys of every
    # head; keys and values above are then placeholders
    with_chunk: tuple[torch.Tensor, torch.Tensor] | None = None
    # with_chunk's keys and values read where they are stored instead: (keys
    # [n, head_dim], values, rows [with_chunk's rows] int64), row i of
    # with_chunk at row rows[i] of the stores. The leaves then hold no values
    # (a zero expanded to their shape) and take the gradients only
    stored: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    # a sweep's carry between chunks (pack_carry_candidates): the (keys,
    # values) stored flat [rows, head_dim], the valid slots packed
    # (packed_rows); keys and values above are then placeholders
    packed_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def __post_init__(self) -> None:
        batch, kv_heads, capacity, _head_dim = self.keys.size()
        assert self.packed_kv is None or all(tensor.ndim == 2 for tensor in self.packed_kv), "packed_kv: [rows, head_dim]"
        assert self.values.size() == self.keys.size(), (
            f"values: {self.values.size()} != keys: {self.keys.size()}"
        )
        _check_scorer_accum(self.scorer_accum, self.scorer_accum_prev, self.keys)
        _check_carry_extras(self, (batch, kv_heads, capacity))
        expected = (batch, kv_heads, capacity)
        for name in ("validity", "orig_pos", "log_retention",
                     "log_retention_prev"):
            tensor = getattr(self, name)
            assert tensor.size() == expected, (
                f"{name}: {tensor.size()} != {expected}"
            )
        assert self.validity.dtype == torch.bool, self.validity.dtype
        assert self.orig_pos.dtype == torch.long, self.orig_pos.dtype
        assert self.log_retention.dtype == torch.float32, self.log_retention.dtype
        assert self.log_retention_prev.dtype == torch.float32, (
            self.log_retention_prev.dtype
        )
        if not self.grad_carry:
            for name in ("keys", "values", "log_retention",
                         "log_retention_prev"):
                assert not getattr(self, name).requires_grad, (
                    f"carried {name} must be detached"
                )

    @property
    def capacity(self) -> int:
        return self.keys.size(2)


def kv_placeholder(validity: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """[*validity.shape, head_dim] of no memory: the keys (or values) of a
    state that holds them flat."""
    return like.new_zeros(()).expand(*validity.shape, like.size(-1))


@dataclass(frozen=True)
class ChunkedTrainingConfig:
    """Flag-gated extend-stage chunking knobs owned by the trainer.

    The configuration is deliberately separate from ``Qwen3ConfigAtom``:
    chunking is a training schedule, not a property baked into an extracted
    inference checkpoint.  ``force_dense`` is the matched full-carry control;
    it forces zero retention penalties and requires ``epsilon == 0``.  Setting
    ``chunk_size`` equal to the packed sequence length is the same-objective
    full-length fidelity arm: it keeps xent, LoRA, scorer, and the canonical
    noise stream identical while removing recurrent boundaries.
    """

    chunk_size: int
    arm: str = "mw"
    epsilon: float = 0.0
    bucket_size: int = 8192
    force_dense: bool = False
    loss_on_assistant_only: bool = False
    # False: full fine-tuning of the base weights instead of LoRA
    lora_enabled: bool = True
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    adapter_init_seed: int = 42
    lora_learning_rate: float = 1.0e-4
    scorer_learning_rate: float | None = None
    embedding_learning_rate: float | None = None
    train_embeddings: bool = True  # False: the input embedding matrix stays frozen
    normalization_learning_rate: float | None = None
    # Clip each optimizer parameter family (lora / scorer / embedding /
    # normalization) to max_grad_norm on its OWN norm instead of one global
    # clip: the scorer's gradient runs 10-100x the LoRA's (gate
    # amplification score_scale / tau), so a global clip at 1.0 scaled every
    # LoRA update by 1/5-1/20 on the mw arm while the dense arm never clipped.
    clip_per_group: bool = False
    # formulation of chunked_dms_attention (CHUNKED_ATTENTION_IMPLS): "tiled",
    # or "plain" for the full-carry control
    attention_impl: str = "tiled"
    # Pad each layer's carry to its OWN survivor bucket instead of the
    # maximum over layers (the tiled kernel's capacity is a runtime argument).
    # It changes neither the loss nor the carried tokens.
    per_layer_capacity: bool = False
    # Source of the multi-window gate noise: a counter-based hash evaluated
    # only at the indices a chunk reads (HashNoise), the only one.
    noise_impl: str = "hash"
    # Run the two retention functions as one Inductor graph each
    # (COMPILED_RETENTION) instead of the eager chain of ~35 small kernels
    # per layer-chunk, twice under activation checkpointing (68508 profile:
    # 35.7 s host for 2.9 s device per step). Not bitwise: fused fp32. The
    # carried keys' products run compiled too (COMPILED_CROSSING_DOTS: one
    # kernel per pass, fp32 over the crossings, no atomics).
    compile_retention: bool = False
    # Route the CARRIED retention's gradient to the qk scorer (mw only):
    # every carried token keeps the detached query sum of its past decisions
    # (scorer_query_accumulators), and a zero-valued surrogate on the carried
    # grid columns (carried_scorer_surrogate) gives the scorer exactly the
    # full-length gradient of those decisions. Keys, values and queries of
    # past chunks stay detached (the designed truncation); the forward values
    # are unchanged. Off = the behaviour of every run so far.
    carried_scorer_grad: bool = False
    # The memory-reads hinge's target as a law of a row's length (reads_law_target):
    # a row of L valid tokens is held to the scheduled compression ratio times
    # (L / reads_law_anchor) ** (1 - reads_law_exponent), so its reads in tokens
    # grow as L ** (1 + reads_law_exponent). 1 = the scheduled ratio at every
    # length. The logged target ratio stays the schedule's (the anchor's).
    reads_law_exponent: float = 1.0
    reads_law_anchor: int = 32768
    # The exponent's ramp: from 1 at step 0 to reads_law_exponent at this step,
    # linearly, then held (a policy trained to the scheduled ratio is moved to
    # the law gradually). 0 = the law from the first step.
    reads_law_ramp_steps: int = 0
    # The retrofit through the chunked trainer (mw arm, full fine-tuning's layout
    # with the base frozen): only the eviction policy trains, and
    # the supervised tokens' loss is the retrofit's KL(student || teacher) to the
    # same model run dense on the whole row (ChunkedExtendModel.teacher_hidden)
    # in place of the cross-entropy. The policy is the start model's.
    retrofit: bool = False

    def reads_law_exponent_at(self, step: int) -> float:
        if self.reads_law_ramp_steps <= 0:
            return self.reads_law_exponent
        return 1.0 - (1.0 - self.reads_law_exponent) * min(1.0, step / self.reads_law_ramp_steps)
    # Windows padded at the end (data.one_per_window): run only the chunks
    # holding a valid token on some rank (every rank runs the same count under
    # FSDP). Trailing padding carries no loss, reads or normaliser share, so
    # the valid positions are unchanged. Off = every chunk of the window.
    trim_padding: bool = False
    # Sort traces within each global optimizer batch before rank sharding.
    # Keeps step membership fixed while reducing padding across micro-steps.
    group_by_length: bool = False
    # Multi-window gate noise per key: "legacy" draws independently at every
    # (key, crossing); "shared_per_key" draws once per key and reuses the
    # draw at all of its crossings (the retrofit's data.multi_window_noise_
    # scheme of the same name), so a key's chance of closure at a constant
    # keep logit does not grow with its age. mw only.
    multi_window_noise_scheme: str = "legacy"
    # Linear warmup of the eviction-policy ("scorer") optimizer group alone:
    # its learning rate is multiplied by r + (1 - r) * min(1, step / N) on
    # top of the shared schedule (N = scorer_warmup_steps, r =
    # scorer_warmup_initial_ratio); every other group keeps the shared
    # schedule. 0 = no warmup.
    scorer_warmup_steps: int = 0
    scorer_warmup_initial_ratio: float = 1.0
    # Policy-gradient objective on rollout rows (data.rollout_targets): the
    # clipped surrogate's (low, high) ratio clip against the sampler's
    # log-probabilities, token-level normalised, no reference term. None =
    # the cross-entropy objectives of every run so far.
    policy_gradient_clip: tuple[float, float] | None = None
    # The sampling temperature of the rollouts: the policy's log-probs are
    # those of logits / temperature, the distribution the sampler drew from.
    policy_gradient_temperature: float = 1.0
    # verl's dual clip (clip_ratio_c): a negative-advantage token's loss is
    # at most -A * c. None = no dual clip.
    policy_gradient_dual_clip: float | None = None
    # verl's decoupled rollout correction for one update per batch,
    # (lower, upper, veto): the clipped surrogate's ratio is taken against the
    # trainer's own log-probabilities at the step (the old policy), and each
    # token's loss is weighted by the importance weight old / sampler, set to
    # zero outside [lower, upper]; a row with any token's weight below veto
    # takes zero weight. Needs the whole row's weights before its first
    # backward: the group steps only. None = the ratio against the sampler.
    policy_gradient_rollout_is: tuple[float, float, float] | None = None
    # > 0 (dense arm, shared_prompt_groups): each group trains unchunked as
    # packed trees of at most this many tokens, the prompt once and as many of
    # its rows' completions as fit, each completion attending to the prompt and
    # to itself; a group that does not fit takes several trees, each with the
    # prompt again. 0 = the chunked step.
    tree_token_budget: int = 0
    # Dense and mw arms: the exact gradient through the carry, by reverse
    # recompute. Dense: a no-grad sweep stores the carry entering the last
    # chunk (the dense carry only appends); the chunks then run last to first,
    # each reading its carried keys and values as inputs whose gradient is
    # added to an fp32 accumulator, with the accumulated gradient of its own
    # keys and values (from every later chunk that read them) injected into
    # its backward. Memory: the stored carry plus an accumulator of its size.
    # Mw: the sweep compacts as training does and stores every carried
    # token's keys, values and key-side keep logit once, plus each
    # boundary's membership and retention; the chunks then run last to first
    # on the rebuilt carries, whose keys, values, key-side keep logits and
    # entering retention are accumulating inputs, and each chunk injects the
    # next carry's accumulated gradients at the slots that carry took from
    # it (exact_carry_injection). Accumulators exist for one carry at a
    # time. The training passes carry no evaluation-rule union (the hinge's
    # value and its logged reads come from the no-grad pre-pass), except under
    # eval_rule_forward, where every pass carries it.
    # Off = the designed truncation (the carry is detached).
    exact_carry_gradient: bool = False
    # > 0: a micro-batch holds that many rows sharing one prompt (the sampler's
    # completions of a pool prompt); the exact carry gradient encodes the shared
    # prefix once (whole chunks before the earliest completion start, the same
    # count on every rank) and trains the completions from its carry (dense and
    # mw arms). Mw: a prompt key draws its gate noise from its group's seed
    # (sample id // group size), not its row's, so the prompt is one
    # computation for the group's rows (HashNoise prompt_seeds)
    shared_prompt_groups: int = 0
    # The tree step's rows share only the start of their prompts (their common prefix is
    # encoded once, each row's own rest of the prompt with its completion)
    shared_prompt_prefix: bool = False
    # Mw arm: every forward attends under the evaluation rule, the attention the
    # inference cache computes (a key is read iff its noise-free cumulative
    # retention at the evaluation temperature is at least log 1/2, with no
    # retention bias), so the policy's log-probabilities are those of the
    # multi-window sampler. The eviction policy's gradient is the noisy soft
    # attention's: its attention over the queries, keys and values held constant
    # enters as a zero-valued term (hard + soft - stop_grad(soft); one call on the
    # tiled kernel), so as attention operands they take the hard attention's
    # gradient, and the retention passes the soft one's to the scorer, the key
    # gate and the features they read. The carry
    # keeps every token the evaluation rule keeps, whatever epsilon says.
    # Off = the noisy soft attention of every run so far.
    eval_rule_forward: bool = False
    # Mw arm: activation checkpointing inside each decoder layer in place of
    # the trainer's whole-layer checkpointing (fsdp_config.activation_
    # checkpointing and gradient_checkpointing off; models.qwen3.train refuses
    # both): the input norm with the projections, and the output projection
    # with the post-attention norm and the MLP, run again in the backward; the
    # carry, retention, attention and read-count work between them runs once
    # and keeps its activations (Qwen3DecoderLayerAtom.chunk_forward_layer_
    # checkpoint). The same values and gradients; more memory per chunk, one
    # forward of that work less per chunk.
    layer_checkpoint: bool = False
    # > 0 (the mw group step's shared prefix under exact_carry_gradient): the
    # sweep keeps the prompt's carry every that many chunk boundaries (its
    # keys and values packed, with the boundary's record) in place of every
    # boundary's record and dropped tokens' keys and values; the reverse pass
    # sweeps each segment of that many chunks again from its carry, runs the
    # segment's chunks last to first and lets its records go. The last
    # segment keeps the first sweep's records. The same gradient; the stored
    # keys, values and records are the kept carries' plus one segment's, for
    # one more sweep of the prompt's other segments. 0 = every boundary's
    # record held from the sweep to its reverse chunk.
    carry_snapshot_chunks: int = 0

    def __post_init__(self) -> None:
        assert self.carry_snapshot_chunks >= 0 and (not self.carry_snapshot_chunks or (
            self.effective_arm == "mw" and self.exact_carry_gradient and self.shared_prompt_groups > 0
        )), "carry_snapshot_chunks: the mw group step's shared prefix (exact_carry_gradient, shared_prompt_groups)"
        assert not self.eval_rule_forward or self.effective_arm == "mw", "eval_rule_forward: the mw arm"
        assert not self.layer_checkpoint or self.effective_arm == "mw", "layer_checkpoint: the mw arm"
        assert 0.0 <= self.reads_law_exponent <= 1.0 and self.reads_law_anchor > 0 and self.reads_law_ramp_steps >= 0, (
            "reads law: an exponent in [0, 1], a positive anchor, a ramp of 0 or more steps",
            self.reads_law_exponent, self.reads_law_anchor, self.reads_law_ramp_steps)
        assert not self.retrofit or (
            self.effective_arm == "mw" and not self.lora_enabled and self.policy_gradient_clip is None
            and self.loss_on_assistant_only and self.shared_prompt_groups == 0
        ), "retrofit: the mw arm's single rows, base frozen (lora_enabled false), KL on the supervised tokens"
        if self.group_by_length and not self.trim_padding:
            raise ValueError("chunked group_by_length requires trim_padding")
        if self.policy_gradient_clip is not None:
            low, high = (float(v) for v in self.policy_gradient_clip)
            assert 0.0 < low < 1.0 and 0.0 < high, (low, high)
            object.__setattr__(self, "policy_gradient_clip", (low, high))
            assert self.loss_on_assistant_only, "the policy gradient supervises completion tokens only"
        assert self.policy_gradient_dual_clip is None or (
            self.policy_gradient_clip is not None and self.policy_gradient_dual_clip > 1.0
        ), ("policy_gradient_dual_clip: the clipped surrogate's, above 1", self.policy_gradient_dual_clip)
        if self.policy_gradient_rollout_is is not None:
            lower, upper, veto = (float(v) for v in self.policy_gradient_rollout_is)
            assert 0.0 <= lower < 1.0 < upper and 0.0 < veto < 1.0, (lower, upper, veto)
            object.__setattr__(self, "policy_gradient_rollout_is", (lower, upper, veto))
            assert self.policy_gradient_clip is not None and self.shared_prompt_groups > 1 and (
                self.exact_carry_gradient or self.tree_token_budget > 0
            ), "policy_gradient_rollout_is: the policy gradient's group steps (a row's weights before its backward)"
        # lora_enabled false: full fine-tuning, every base parameter at the trainer's learning rate
        assert self.lora_enabled or (
            self.train_embeddings and self.embedding_learning_rate is None and self.normalization_learning_rate is None
        ), "full fine-tuning trains every base parameter at hf_trainer.learning_rate"
        assert self.tree_token_budget >= 0, self.tree_token_budget
        assert not self.tree_token_budget or (
            self.effective_arm == "dense" and self.shared_prompt_groups > 1 and self.policy_gradient_clip is not None
            and not self.exact_carry_gradient
        ), "tree_token_budget: the dense arm's policy-gradient group step, unchunked"
        assert not self.shared_prompt_prefix or self.tree_token_budget > 0, "shared_prompt_prefix: the tree step's"
        assert self.policy_gradient_temperature > 0.0, self.policy_gradient_temperature
        assert not self.exact_carry_gradient or not self.carried_scorer_grad, (
            "exact_carry_gradient: without carried_scorer_grad (the exact chain carries the scorer's gradient)"
        )
        assert not self.exact_carry_gradient or self.lora_dropout == 0.0, (
            "exact_carry_gradient: the reverse pass must reproduce the sweep's forward (lora_dropout 0)"
        )
        assert self.policy_gradient_temperature == 1.0 or self.policy_gradient_clip is not None, (
            "policy_gradient_temperature applies to the policy-gradient objective only"
        )
        assert self.chunk_size > 0, self.chunk_size
        assert self.arm in ("mw", "dense"), self.arm
        assert not self.carried_scorer_grad or (
            self.effective_arm == "mw"
        ), "carried_scorer_grad trains the multi-window qk scorer: mw arm only"
        assert self.attention_impl in CHUNKED_ATTENTION_IMPLS, self.attention_impl
        assert self.noise_impl == "hash", self.noise_impl
        assert self.multi_window_noise_scheme in ("legacy", "shared_per_key"), (
            self.multi_window_noise_scheme
        )
        if self.multi_window_noise_scheme == "shared_per_key":
            assert self.effective_arm == "mw", "multi_window_noise_scheme shared_per_key: mw arm"
        assert self.scorer_warmup_steps >= 0, self.scorer_warmup_steps
        assert 0.0 < self.scorer_warmup_initial_ratio <= 1.0, self.scorer_warmup_initial_ratio
        if self.scorer_warmup_steps:
            assert self.effective_arm == "mw", (
                "scorer_warmup_steps warms the eviction-policy group: mw / sw arms only"
            )
        if self.attention_impl == "plain":
            assert self.force_dense, (
                "attention_impl='plain' drops the retention score_mod: only the "
                "full-carry control (force_dense) has zero retention everywhere"
            )
        assert self.bucket_size > 0, self.bucket_size
        assert not self.per_layer_capacity or self.attention_impl == "tiled", (
            "per_layer_capacity needs attention_impl='tiled' (static-shape "
            "FlexAttention graphs would recompile per layer capacity)"
        )
        epsilon = float(self.epsilon)
        assert math.isfinite(epsilon) and 0.0 <= epsilon <= 0.5, epsilon
        assert self.lora_rank > 0, self.lora_rank
        assert self.lora_alpha > 0, self.lora_alpha
        assert math.isfinite(self.lora_dropout) and 0.0 <= self.lora_dropout < 1.0
        assert self.lora_target_modules, "lora_target_modules is empty"
        assert len(set(self.lora_target_modules)) == len(self.lora_target_modules)
        assert self.adapter_init_seed >= 0, self.adapter_init_seed
        assert math.isfinite(self.lora_learning_rate) and self.lora_learning_rate > 0
        if not self.train_embeddings:
            assert self.embedding_learning_rate is None, (
                "embedding_learning_rate is meaningless with train_embeddings=False"
            )
        for name in (
            "scorer_learning_rate",
            "embedding_learning_rate",
            "normalization_learning_rate",
        ):
            learning_rate = getattr(self, name)
            if learning_rate is None:
                continue
            assert (
                math.isfinite(learning_rate) and learning_rate > 0
            ), (name, learning_rate)
        if self.force_dense:
            assert epsilon == 0.0, (
                "force_dense is the full-carry control and requires epsilon=0"
            )
        if self.arm == "dense":
            assert self.force_dense, "arm='dense' requires force_dense=true"

    @property
    def effective_arm(self) -> str:
        """Return the explicit experiment arm, preserving old dense configs."""
        return "dense" if self.force_dense else self.arm


@dataclass
class ChunkedModelInput:
    """Sequence-global inputs for one model chunk.

    ``carried_states`` and every value returned from the boundary finalizer
    are trainer locals.  They are never registered as module buffers and
    therefore never enter checkpoints.  ``noise`` is a HashNoise: a layer
    asks it for the draws of one chunk only.
    """

    chunk_start: int
    global_seq_len: int
    sequence_validity: torch.Tensor
    full_dense_interactions: torch.Tensor
    carried_states: list[CarriedLayerState] | None
    epsilon: float
    bucket_size: int
    force_dense: bool
    noise: HashNoise
    attention_impl: str = "tiled"
    compile_retention: bool = False
    carried_scorer_grad: bool = False
    # memory-reads hinge: the evaluation rule's temperature (the noise-free
    # twin of every retention is folded, carried and counted); None = off
    eval_tau: float | None = None
    # memory-reads hinge, training pass: [batch] 0/1 per row, 1 where the
    # row's evaluation-rule reads exceed the target (from the trainer's
    # no-grad pass over the whole row); the reads loss of row r becomes
    # active_r * its noisy reads (the hinge's gradient); or a function of the
    # chunk's own evaluation-rule reads [batch] returning it (a row's last
    # chunk under eval_rule_forward, whose reads complete the row's)
    memory_reads_hinge_active: torch.Tensor | Callable | None = None
    # reverse recompute (exact_carry_gradient): every layer returns its own
    # keys and values with their graph and builds no carry
    own_kv: bool = False
    # mw reverse recompute (exact_carry_gradient): "sweep" = the no-grad pass,
    # which compacts and also returns each layer's candidates; "reverse" =
    # a pass over a rebuilt carry, whose candidates keep their graph and are
    # returned uncompacted, without the carry's keys and values (those reach
    # their accumulators directly) but with the chunk's own; "graph" = the
    # same with the keys and values in the candidates (the tests' in-graph
    # reference compacts them)
    exact_pass: str | None = None
    # "sweep": whether the boundary's record keeps the keys and values of the
    # carried tokens it drops (sweep_layer_boundary)
    sweep_dropped_kv: bool = True
    # ChunkedTrainingConfig.eval_rule_forward (needs eval_tau: the evaluation
    # rule's twin is the attention's mask)
    eval_rule_forward: bool = False
    # False: the chunk's evaluation-rule reads are not counted (a reverse
    # forward whose row gate is given: nothing reads them)
    eval_reads: bool = True
    # ChunkedTrainingConfig.layer_checkpoint
    layer_checkpoint: bool = False

    def __post_init__(self) -> None:
        assert self.attention_impl in CHUNKED_ATTENTION_IMPLS, self.attention_impl
        assert self.exact_pass in (None, "sweep", "reverse", "graph"), self.exact_pass
        assert not self.eval_rule_forward or self.eval_tau is not None
        assert self.memory_reads_hinge_active is None or self.eval_tau is not None or (
            self.exact_pass in ("reverse", "graph")
        )
        assert self.chunk_start >= 0, self.chunk_start
        assert self.global_seq_len > self.chunk_start, (
            self.global_seq_len,
            self.chunk_start,
        )
        assert self.sequence_validity.ndim == 2
        assert self.sequence_validity.dtype == torch.bool
        assert self.sequence_validity.size(1) == self.global_seq_len
        assert self.full_dense_interactions.size() == (
            self.sequence_validity.size(0),
        )
        assert self.bucket_size > 0, self.bucket_size


@dataclass(frozen=True)
class ChunkedLayerInput:
    """Layer-local view of :class:`ChunkedModelInput`."""

    carried: CarriedLayerState | None
    noise: HashNoise
    layer_idx: int
    chunk_start: int
    global_seq_len: int
    sequence_validity: torch.Tensor
    epsilon: float
    force_dense: bool
    is_final_chunk: bool
    attention_impl: str = "tiled"
    compile_retention: bool = False
    carried_scorer_grad: bool = False
    eval_tau: float | None = None
    own_kv: bool = False
    # mw reverse recompute: the carry candidates keep their graph; without
    # candidate_kv they hold no keys and values and the layer returns its own
    grad_candidates: bool = False
    candidate_kv: bool = True
    # eval_rule_forward: attend under the evaluation rule; soft_backward adds the
    # noisy soft attention's zero-valued gradient term (every pass whose backward runs)
    eval_rule_forward: bool = False
    soft_backward: bool = False
    # which read counts the layer makes: the noisy ones feed the reads loss's
    # gradient and the logged interactions (not a sweep's: nothing reads them),
    # the evaluation rule's the hinge's value (ChunkedModelInput.eval_reads)
    noisy_reads: bool = True
    eval_reads: bool = True
    # ChunkedTrainingConfig.layer_checkpoint
    layer_checkpoint: bool = False


@_profiled("eval_rule_bias")
def eval_rule_bias(log_retention: torch.Tensor) -> torch.Tensor:
    """The evaluation rule's attention bias from its cumulative log-retention
    (an in-chunk retention or a carried grid): 0 where the key is kept
    (retention >= log 1/2, the inference cache's rule), the attention mask
    value where it is evicted."""
    from atom.attention import MASK_VALUE

    return torch.where(
        log_retention >= math.log(0.5), torch.zeros_like(log_retention), torch.full_like(log_retention, MASK_VALUE)
    )


def held_retention_grid(retention: torch.Tensor, columns: int) -> torch.Tensor:
    """[batch * kv_heads, slots, columns] from one retention decision per key
    [batch, kv_heads, slots] (dms_multi_window_gate_only): every crossing holds it."""
    return retention.flatten(0, 1).unsqueeze(-1).expand(-1, -1, columns)


def crossings_decided_before(
    orig_pos: torch.Tensor, chunk_start: int, window_size: int
) -> torch.Tensor:
    """Number of crossings of each carried token already decided in past
    chunks: ceil((chunk_start - orig_pos) / window_size), elementwise.
    Callers guarantee orig_pos < chunk_start for valid entries; padding
    entries produce clamped garbage the validity mask hides."""
    assert chunk_start > 0, f"chunk_start: {chunk_start} is not positive"
    return torch.clamp(
        (chunk_start - orig_pos + window_size - 1) // window_size, min=0
    )


# =============================================================================
# Chunked cumulative log-retention
# =============================================================================


@_profiled("inchunk_retention")
def compute_inchunk_log_retention(
    key_features: torch.Tensor,
    decision_features: torch.Tensor,
    window_size: int,
    initial_alpha_bias: float,
    score_scale: float,
    tau: float,
    noise: torch.Tensor | None = None,
    key_bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Cumulative log-retention for tokens BORN in the current chunk, over the
    crossings whose decision positions fall in the chunk.

    key_bias (optional): [batch, kv_heads, chunk_len], each key's key-side
    keep logit (multi_window_key_gate), added at every crossing as in the
    full-length fold.

    key_features/decision_features: [batch, kv_heads, chunk_len, r], the
    chunk's slice of the full-sequence features. noise (optional):
    [batch, kv_heads, chunk_len, chunk_len // window_size] -- the global
    noise tensor gathered at (local key index, local crossing index), i.e.
    noise[..., k_local, m] must equal the full-sequence draw for token
    chunk_start + k_local at global crossing m (in-chunk tokens have
    crossings_decided_before == 0, so local crossing == global crossing).

    Differs from the full-length function's validity by design: crossing m is
    computed for every key with a DECISION position in the chunk
    (k_local <= chunk_len - 1 - m * W), including tail decisions whose
    application starts in the next chunk -- those entries are exactly the
    carry the next chunk's r_base needs. Application/global-sequence validity
    is the consumer's concern (score_mod never gathers them early; the reads
    loss masks by global validity). FINAL-CHUNK caveat: this
    function never freezes at GLOBAL validity (unlike the carried grid), so
    for tokens born in the LAST chunk the entries at globally-invalid
    crossings keep accumulating invalid decisions. No consumer can reach
    them -- attention only ever applies globally valid crossings and no
    window boundary follows the final chunk -- but a carry step must never
    build r_base from them: build no carry after the final chunk (or freeze
    by global validity first).

    Returns [batch * kv_heads, chunk_len, chunk_len // window_size] fp32, or
    None when chunk_len <= window_size... never: chunk_len % W == 0 and
    chunk_len >= W is asserted, and crossing 0 always exists (decision at the
    token itself), so the grid is always produced.
    """
    batch, kv_heads, chunk_len, _r = key_features.size()
    assert decision_features.size() == key_features.size(), (
        f"decision_features: {decision_features.size()} != "
        f"key_features: {key_features.size()}"
    )
    assert window_size > 0, f"window_size: {window_size} is not positive"
    assert chunk_len % window_size == 0, (
        f"chunk_len: {chunk_len} is not divisible by window_size: {window_size}"
    )
    tau = float(tau)
    assert math.isfinite(tau) and tau > 0, f"tau: {tau} is not finite positive"
    initial_alpha_bias = float(initial_alpha_bias)
    assert initial_alpha_bias >= 0, f"initial_alpha_bias: {initial_alpha_bias}"
    score_scale = float(score_scale)
    assert score_scale > 0, f"score_scale: {score_scale} is not positive"

    num_crossings = chunk_len // window_size
    page_batch = batch * kv_heads
    key_low_rank = key_features.reshape(page_batch, chunk_len, -1)
    decision_low_rank = decision_features.reshape(page_batch, chunk_len, -1)
    if noise is not None:
        assert noise.size() == (batch, kv_heads, chunk_len, num_crossings), (
            f"noise: {noise.size()} != "
            f"{(batch, kv_heads, chunk_len, num_crossings)}"
        )
        noise = noise.reshape(page_batch, chunk_len, num_crossings)
    if key_bias is not None:
        assert key_bias.size() == (batch, kv_heads, chunk_len), key_bias.size()
        key_bias = key_bias.reshape(page_batch, chunk_len).float()

    log_retention = key_low_rank.new_zeros(
        (page_batch, chunk_len, num_crossings), dtype=torch.float32
    )
    previous = None
    for crossing_idx in range(num_crossings):
        decision_offset = crossing_idx * window_size
        # decision position k + m*W must be < chunk_len (in-chunk decision)
        valid_len = chunk_len - decision_offset
        pair_logits = (
            key_low_rank[:, :valid_len, :].float()
            * decision_low_rank[:, decision_offset:, :].float()
        ).sum(dim=-1)
        keep_logits = pair_logits * score_scale + initial_alpha_bias
        if key_bias is not None:
            keep_logits = keep_logits + key_bias[:, :valid_len]
        if noise is not None:
            keep_logits = keep_logits + noise[:, :valid_len, crossing_idx].float()
        keep_logits = keep_logits / tau
        crossing_log_retention = torch.nn.functional.logsigmoid(keep_logits)
        if previous is None:
            current = crossing_log_retention
        else:
            current = previous[:, :valid_len] + crossing_log_retention
        log_retention[:, :valid_len, crossing_idx] = current
        previous = current
    return log_retention


def _crossing_dots(keys: torch.Tensor, features: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """[n, crossings] fp32: entry (s, m) is the fp32 dot product of key s
    ([n, d]) with the features' row rows[s, m] ([N, d]): its score at its m-th
    crossing in the chunk. Compiled, the gather, the widening, the product and
    the sum are one kernel (the gathered rows are never materialised)."""
    return (keys.float().unsqueeze(1) * features[rows].float()).sum(dim=-1)


def _crossing_dots_keys_grad(grad: torch.Tensor, features: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """[n, d] fp32: the sum over the crossings m of grad[s, m] * features[rows[s, m]]."""
    return (grad.unsqueeze(-1) * features[rows].float()).sum(dim=1)


def _crossing_dots_features_grad(grad: torch.Tensor, keys: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """[pages, crossings, window, d] fp32, the features' gradient by row (row
    m * window + r of a page): the sum over the slots of cells[page, :, r] (the
    page's carried keys of residue r, by the window they entered the chunk
    from; -1 where none) of grad[slot, m] * keys[slot], in fp32 and in window
    order. Every row is the sum of its own slots: no two slots add into one row
    concurrently, so no atomics and the same bits on every run."""
    taken = cells >= 0
    at = cells.clamp(min=0)
    held = torch.where(taken.unsqueeze(-1), keys[at].float(), 0.0)
    return torch.stack([(torch.where(taken, grad[at, m], 0.0).unsqueeze(-1) * held).sum(dim=1)
                        for m in range(grad.size(1))], dim=1)


# The carried keys' products (_CrossingDots), eager and compiled. The compiled
# twins read activations only (no parameters: not the FSDP hazard behind
# atom.core's ATOM_DISABLE_CORE_COMPILE), with dynamic shapes from the first call:
# one graph for every carry size, so a chunk's sweep and its reverse pass run
# one kernel with one autotuned configuration.
CROSSING_DOTS = (_crossing_dots, _crossing_dots_keys_grad, _crossing_dots_features_grad)
COMPILED_CROSSING_DOTS = tuple(torch.compile(fn, dynamic=True) for fn in CROSSING_DOTS)


def _slot_cells(cells: torch.Tensor, pages: int, windows: int, window_size: int) -> torch.Tensor:
    """[pages, windows, window_size] int64: the slot at each (page, window it
    entered the chunk from, residue), -1 where none; ``cells`` holds each
    slot's flat cell, an invalid slot's the one past the last (dropped)."""
    table = torch.full((pages * windows * window_size + 1,), -1, dtype=torch.long, device=cells.device)
    table[cells] = torch.arange(cells.numel(), device=cells.device)
    return table[:-1].view(pages, windows, window_size)


class _CrossingDots(torch.autograd.Function):
    """[n, crossings] fp32: each carried key's product with the decision
    features at each of its crossings in the chunk (_crossing_dots; ``fns``:
    CROSSING_DOTS or COMPILED_CROSSING_DOTS), the keys and the features given
    detached, so every pass calls one graph. Backward, in fp32: the keys'
    gradient sums the crossings and is rounded once; the features' gradient of
    a row sums its slots in window order (``cells``: each slot's flat cell of
    _slot_cells, ``windows`` per page and residue) and is rounded once.
    ``store`` and ``held_rows`` (CarriedLayerState.stored): the keys' values
    are the store's rows, read in each pass; ``keys`` then takes the gradient
    only. The node keeps its inputs, never a gathered row."""

    @staticmethod
    def forward(ctx, keys, features, rows, cells, windows, window_size, fns, store=None, held_rows=None):
        ctx.save_for_backward(keys, features, rows, cells, *(() if store is None else (store, held_rows)))
        ctx.windows, ctx.window_size, ctx.fns = windows, window_size, fns
        if rows.size(0) == 0:  # a carry with no slot (every carried token evicted)
            return features.new_zeros(rows.shape, dtype=torch.float32)
        held = keys if store is None else store[held_rows]
        return fns[0](held.detach(), features.detach(), rows)

    @staticmethod
    def backward(ctx, grad):
        keys, features, rows, cells, *stored = ctx.saved_tensors
        if rows.size(0) == 0:
            return keys.new_zeros(keys.shape), torch.zeros_like(features), *([None] * 7)
        grad, grad_keys, grad_features = grad.contiguous(), None, None
        if ctx.needs_input_grad[0]:
            grad_keys = ctx.fns[1](grad, features.detach(), rows).to(keys.dtype)
        if ctx.needs_input_grad[1]:
            held = stored[0][stored[1]] if stored else keys
            pages = features.size(0) // (rows.size(1) * ctx.window_size)
            table = _slot_cells(cells, pages, ctx.windows, ctx.window_size)
            grad_features = ctx.fns[2](grad, held.detach(), table).to(features.dtype).view(features.shape)
        return grad_keys, grad_features, None, None, None, None, None, None, None


def _first_decision(orig_pos: torch.Tensor, chunk_start: int, window_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(crossings decided before the chunk, local index of the first decision
    position inside it) of each carried token."""
    c_pre = crossings_decided_before(orig_pos, chunk_start, window_size)
    return c_pre, torch.clamp(orig_pos + c_pre * window_size - chunk_start, min=0, max=window_size - 1)


@_profiled("carried_pair_logits")
def carried_pair_logits(
    carried: CarriedLayerState, decision_features: torch.Tensor, chunk_start: int, window_size: int,
    pages: torch.Tensor | None = None, compiled: bool = False,
) -> torch.Tensor:
    """[rows, capacity, chunk_len // window_size] fp32: each carried key's
    product with the decision features at each of its crossings in the
    chunk (arguments and rows as compute_carried_log_retention_grid), by
    _CrossingDots (``compiled``: its compiled kernels)."""
    batch, kv_heads, chunk_len, rank = decision_features.size()
    assert chunk_start > 0 and chunk_start % window_size == 0, (chunk_start, window_size)
    capacity, num_new, windows = carried.capacity, chunk_len // window_size, chunk_start // window_size
    rows = batch * kv_heads if pages is None else 1
    c_pre, first_local = _first_decision(carried.orig_pos.reshape(rows, capacity), chunk_start, window_size)
    page = torch.arange(rows, device=c_pre.device).view(rows, 1) if pages is None else pages.view(1, capacity)
    first = (first_local + page * chunk_len).flatten()
    crossing_rows = first.unsqueeze(-1) + torch.arange(num_new, device=first.device) * window_size
    # a valid slot's cell: its page, the window it entered the chunk from (c_pre - 1), its residue
    cells = torch.where(
        carried.validity.reshape(rows, capacity), (page * windows + c_pre - 1) * window_size + first_local,
        batch * kv_heads * windows * window_size,
    ).flatten()
    stored = (None, None) if carried.stored is None else (carried.stored[0], carried.stored[2])
    logits = _CrossingDots.apply(
        carried.keys.reshape(-1, rank), decision_features.reshape(-1, rank), crossing_rows, cells, windows,
        window_size, COMPILED_CROSSING_DOTS if compiled else CROSSING_DOTS, *stored)
    return logits.view(rows, capacity, num_new)


@_profiled("carried_retention_grid")
def compute_carried_log_retention_grid(
    carried: CarriedLayerState,
    decision_features: torch.Tensor,
    chunk_start: int,
    window_size: int,
    initial_alpha_bias: float,
    score_scale: float,
    tau: float,
    global_seq_len: int,
    noise: torch.Tensor | None = None,
    key_bias: torch.Tensor | None = None,
    seed_log_retention: torch.Tensor | None = None,
    seed_log_retention_prev: torch.Tensor | None = None,
    pages: torch.Tensor | None = None,
    pair_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Retention grid for CARRIED tokens over the current chunk's decisions.

    pair_logits (optional): carried_pair_logits of the same arguments, when
    the caller computed them (the compiled twin: outside its graph).

    pages (optional; packed_carried_grid): the carry comes packed as one row
    of slots [1, 1, slots], slot s a token of page pages[s] (batch * kv_heads
    + kv_head) of decision_features; the grid is then [1, slots, ...].

    key_bias (optional): [batch, kv_heads, capacity], the carried tokens'
    key-side keep logits (carried.key_bias). seed_log_retention(_prev)
    (optional, both or neither): the pre-chunk cumulatives the grid extends
    in place of carried.log_retention(_prev) (the evaluation rule's twin).

    decision_features: [batch, kv_heads, chunk_len, r] for the chunk. For the
    qk scorer the carried key features are carried.keys themselves.
    noise (optional): [batch, kv_heads, capacity, chunk_len // window_size],
    the global draws gathered at (orig_pos, global crossing) by the caller
    (regenerate-and-gather, idea-note item 6).

    Returns grid [batch * kv_heads, capacity, chunk_len // window_size + 2]
    fp32: index 0 is the detached second-to-last pre-chunk cumulative, index
    1 the detached last pre-chunk cumulative, and index m + 2 extends the
    latter with the chunk's first m + 1 in-graph decisions. Decisions past a token's
    GLOBAL validity (orig_pos + (c + 1) * W >= global_seq_len) contribute
    zero and freeze the grid at its last valid value, so gathers and the
    reads loss see exactly the full-length values. Invalid (padding) slots
    produce garbage the caller masks with carried.validity.
    """
    batch, kv_heads, chunk_len, _r = decision_features.size()
    capacity = carried.capacity
    assert chunk_start % window_size == 0 and chunk_start > 0, chunk_start
    assert chunk_len % window_size == 0, (chunk_len, window_size)
    assert global_seq_len >= chunk_start + chunk_len, (
        f"global_seq_len: {global_seq_len} < chunk end: {chunk_start + chunk_len}"
    )
    tau = float(tau)
    assert math.isfinite(tau) and tau > 0, f"tau: {tau} is not finite positive"

    num_new = chunk_len // window_size
    # the carry's rows of slots: one per page, or one in all (packed)
    page_batch = batch * kv_heads if pages is None else 1
    # explicit width: capacity is 0 when a layer evicted every carried token
    # before a bucket-multiple chunk, and -1 is ambiguous on an empty tensor
    if pair_logits is None:
        pair_logits = carried_pair_logits(carried, decision_features, chunk_start, window_size, pages)
    orig_pos = carried.orig_pos.reshape(page_batch, capacity)
    if noise is not None:
        assert noise.shape[2:] == (capacity, num_new), f"noise: {noise.size()} != {(capacity, num_new)}"
        noise = noise.reshape(page_batch, capacity, num_new)
    if key_bias is not None:
        assert key_bias.size(2) == capacity, key_bias.size()
        key_bias = key_bias.reshape(page_batch, capacity).float()
    assert (seed_log_retention is None) == (seed_log_retention_prev is None)
    if seed_log_retention is None:
        seed_log_retention = carried.log_retention
        seed_log_retention_prev = carried.log_retention_prev

    c_pre = _first_decision(orig_pos, chunk_start, window_size)[0]

    grid = seed_log_retention.reshape(page_batch, capacity).new_zeros(
        (page_batch, capacity, num_new + 2)
    )
    grid[:, :, 0] = seed_log_retention_prev.reshape(page_batch, capacity)
    grid[:, :, 1] = seed_log_retention.reshape(page_batch, capacity)
    previous = grid[:, :, 1]
    for m in range(num_new):
        keep_logits = pair_logits[:, :, m] * float(score_scale) + float(initial_alpha_bias)
        if key_bias is not None:
            keep_logits = keep_logits + key_bias
        if noise is not None:
            keep_logits = keep_logits + noise[:, :, m].float()
        keep_logits = keep_logits / tau
        crossing_log_retention = torch.nn.functional.logsigmoid(keep_logits)
        # global crossing index of this decision; valid iff its application
        # window starts inside the global sequence
        global_crossing = c_pre + m
        application_start = orig_pos + (global_crossing + 1) * window_size
        crossing_valid = application_start < global_seq_len
        current = previous + torch.where(
            crossing_valid,
            crossing_log_retention,
            torch.zeros_like(crossing_log_retention),
        )
        grid[:, :, m + 2] = current
        previous = current
    return grid


def packed_carried_grid(
    grid_fn, carried: CarriedLayerState, noise: torch.Tensor | None = None, eval_kwargs: dict | None = None,
    compiled: bool = False, **kwargs
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """compute_carried_log_retention_grid (``grid_fn``: it or its compiled
    twin) over the carry's valid slots only, packed as one row (every head
    its own count), so the scorer's products are of the keys the carry
    holds, not of a rectangle padded to the largest head, and a carry stored
    flat (CarriedLayerState.with_chunk, stored) is read in place. Returns the
    padded grid [batch * kv_heads, capacity, ...], zeros on the padding slots.
    ``eval_kwargs`` (the evaluation rule's twin: its tau and seeds, no noise):
    also that grid, without gradient, on the same packing and the same
    products (carried_pair_logits, computed once; ``compiled``: its compiled
    kernels): (grid, eval grid)."""
    batch, kv_heads, capacity = carried.validity.shape
    if carried.with_chunk is None:
        index = carried.validity.nonzero(as_tuple=True)
    else:  # stored flat: its rows are its valid slots, then the chunk's keys of every head
        chunk = batch * kv_heads * kwargs["decision_features"].size(2)
        index = mask_slots(carried.validity, carried.with_chunk[0].size(0) - chunk)
    row = lambda tensor: None if tensor is None else tensor[index][None, None]
    keys = carried.keys[index] if carried.with_chunk is None else carried.with_chunk[0][: index[0].numel()]
    packed = CarriedLayerState(
        stored=None if carried.stored is None else (*carried.stored[:2], carried.stored[2][: index[0].numel()]),
        keys=keys[None, None], values=keys.new_zeros(()).expand(1, 1, *keys.shape),
        validity=carried.validity[index][None, None], orig_pos=row(carried.orig_pos),
        log_retention=row(carried.log_retention), log_retention_prev=row(carried.log_retention_prev),
        grad_carry=carried.grad_carry, eval_log_retention=row(carried.eval_log_retention),
        eval_log_retention_prev=row(carried.eval_log_retention_prev),
    )
    rowed = lambda named: {
        name: row(value) if name in ("key_bias", "seed_log_retention", "seed_log_retention_prev") else value
        for name, value in named.items()}
    kwargs, pages = rowed(kwargs), index[0] * kv_heads + index[1]
    logits = carried_pair_logits(
        packed, kwargs["decision_features"], kwargs["chunk_start"], kwargs["window_size"], pages, compiled)

    def padded(grid):
        out = grid.new_zeros((batch, kv_heads, capacity, grid.size(-1)))
        out[index] = grid[0]
        return out.view(batch * kv_heads, capacity, grid.size(-1))

    grid = padded(grid_fn(carried=packed, noise=row(noise), pages=pages, pair_logits=logits, **kwargs))
    if eval_kwargs is None:
        return grid
    with torch.no_grad():
        return grid, padded(grid_fn(carried=packed, noise=None, pages=pages, pair_logits=logits.detach(),
                                    **{**kwargs, **rowed(eval_kwargs)}))


# ChunkedTrainingConfig.compile_retention selects these twins of the two
# functions above: each one Inductor graph, no graph break, dynamic over the
# carried capacity and the chunk start after the first recompile (the loop
# bound chunk_len // W stays specialised: one more graph for a shorter final
# chunk); eager under ATOM_DISABLE_CORE_COMPILE=1 (atom.core's convention). The
# noise draws stay OUTSIDE and enter as tensors, so the noise is never traced;
# so do the carried keys' products with the decision features
# (carried_pair_logits): traced, the graph would keep the gathered features of
# every crossing for its backward.
def _with_pair_logits(grid_fn):
    def grid(carried, decision_features, chunk_start, window_size, pages=None, pair_logits=None, **kwargs):
        if pair_logits is None:
            pair_logits = carried_pair_logits(
                carried, decision_features, chunk_start, window_size, pages, compiled=True)
        return grid_fn(carried=carried, decision_features=decision_features, chunk_start=chunk_start,
                       window_size=window_size, pages=pages, pair_logits=pair_logits, **kwargs)

    return grid


COMPILED_RETENTION = (
    _profiled("inchunk_retention")(_compile_unless_disabled(
        getattr(compute_inchunk_log_retention, "__wrapped__", compute_inchunk_log_retention))),
    _profiled("carried_retention_grid")(_with_pair_logits(_compile_unless_disabled(
        getattr(compute_carried_log_retention_grid, "__wrapped__", compute_carried_log_retention_grid)))),
)


# =============================================================================
# Carried scorer gradient (ChunkedTrainingConfig.carried_scorer_grad)
# =============================================================================
#
# A crossing's retention term is logsigmoid(x), x = (score_scale * q^T F k +
# bias + noise) / tau (qk scorer: decision feature q F, key feature k), so
# d term / dF = (score_scale / tau) * sigmoid(-x) q k^T and, summed over a
# token's decided crossings, d log_retention / dF = a k^T with a the
# accumulated sigmoid(-x)-weighted decision queries. A carried token therefore
# needs one [head_dim] vector per retention value it carries, never the past
# queries themselves.


@_profiled("scorer_query_accumulators")
@torch.no_grad()
def scorer_query_accumulators(
    carried: CarriedLayerState | None,
    query_features: torch.Tensor,
    inchunk_log_retention: torch.Tensor,
    carried_grid: torch.Tensor | None,
    chunk_start: int,
    window_size: int,
    score_scale: float,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(scorer_accum, scorer_accum_prev) of the next boundary's candidate
    slots concat(carried, chunk), each [batch, kv_heads, capacity + chunk_len,
    head_dim] fp32.

    query_features: [batch, kv_heads, chunk_len, head_dim], the qk scorer's
    input (GQA-mean post-RoPE queries). Each crossing's term is read back from
    the retention outputs as a difference of consecutive cumulatives
    (exactly zero for crossings past global validity and for the in-chunk
    entries with no decision in the chunk), and sigmoid(-x) = -expm1(term).
    The slots follow build_carry_candidates: a carried token extends its
    entering sums by all the chunk's decisions (grid[:, :, -1] / [:, :, -2]);
    a chunk token sums its in-chunk decisions through last_m / previous_m.
    """
    batch, kv_heads, chunk_len, head_dim = query_features.size()
    page_batch = batch * kv_heads
    num_new = chunk_len // window_size
    coefficient = float(score_scale) / float(tau)
    queries = query_features.reshape(page_batch, chunk_len, head_dim).float()

    # chunk tokens: decision m of token k sits at k + m W (< chunk_len)
    local = torch.arange(chunk_len, device=queries.device)
    decided = local.view(chunk_len, 1) < (
        chunk_len - torch.arange(num_new, device=queries.device) * window_size
    ).view(1, num_new)
    cumulative = inchunk_log_retention.float()
    terms = cumulative - torch.nn.functional.pad(cumulative, (1, 0))[..., :num_new]
    weights = -torch.expm1(torch.where(decided, terms, torch.zeros_like(terms))) * coefficient
    running = queries.new_zeros((page_batch, chunk_len, head_dim))
    new_base = torch.zeros_like(running)
    new_prev = torch.zeros_like(running)
    for m in range(num_new):
        valid_len = chunk_len - m * window_size
        running[:, :valid_len] += weights[:, :valid_len, m, None] * queries[:, m * window_size:]
        # tokens whose last in-chunk decision is m: [valid_len - W, valid_len)
        low = max(valid_len - window_size, 0)
        new_base[:, low:valid_len] = running[:, low:valid_len]
        # previous_m == m: last_m == m + 1, plus last_m == 0 duplicating base
        prev_low = max(valid_len - 2 * window_size, 0)
        new_prev[:, prev_low:low] = running[:, prev_low:low]
        if m == 0:
            new_prev[:, low:valid_len] = running[:, low:valid_len]
    new_base = new_base.reshape(batch, kv_heads, chunk_len, head_dim)
    new_prev = new_prev.reshape(batch, kv_heads, chunk_len, head_dim)
    if carried is None:
        return new_base, new_prev

    assert carried.scorer_accum is not None, "carried_scorer_grad needs accumulators on every carry"
    capacity = carried.capacity
    orig_pos = carried.orig_pos.reshape(page_batch, capacity)
    c_pre = crossings_decided_before(orig_pos, chunk_start, window_size)
    first_local = torch.clamp(orig_pos + c_pre * window_size - chunk_start, min=0, max=window_size - 1)
    grid = carried_grid.float()
    carried_terms = grid[:, :, 2:] - grid[:, :, 1:-1]
    carried_weights = -torch.expm1(carried_terms) * coefficient
    carried_weights = carried_weights * carried.validity.reshape(page_batch, capacity, 1)
    base = carried.scorer_accum.reshape(page_batch, capacity, head_dim).clone()
    prev = base
    for m in range(num_new):
        if m == num_new - 1:
            prev = base.clone()
        index = (first_local + m * window_size).unsqueeze(-1).expand(-1, -1, head_dim)
        base += carried_weights[:, :, m, None] * torch.gather(queries, 1, index)
    base = base.reshape(batch, kv_heads, capacity, head_dim)
    prev = prev.reshape(batch, kv_heads, capacity, head_dim)
    return torch.cat([base, new_base], dim=2), torch.cat([prev, new_prev], dim=2)


def carried_scorer_surrogate(
    carried: CarriedLayerState, qk_scorer: torch.Tensor, num_new: int
) -> torch.Tensor:
    """Zero-valued [batch * kv_heads, capacity, num_new + 2] addend for the
    carried grid whose gradient reaches the qk scorer F [kv_heads, head_dim,
    head_dim] exactly as the full-length path would: column 0 carries the
    second-to-last retention (scorer_accum_prev), every later column the
    last one (scorer_accum), which each in-chunk cumulative extends."""
    assert carried.scorer_accum is not None, "carried_scorer_grad needs accumulators on every carry"
    assert carried.with_chunk is None, "a carry stored flat has no padded keys"
    batch, kv_heads, capacity, _head_dim = carried.keys.size()
    keys = carried.keys.float()
    scorer = qk_scorer.float()

    def surrogate(accum: torch.Tensor) -> torch.Tensor:
        value = (torch.einsum("bhcd,hde->bhce", accum, scorer) * keys).sum(dim=-1)
        return value - value.detach()

    prev = surrogate(carried.scorer_accum_prev).unsqueeze(-1)
    base = surrogate(carried.scorer_accum).unsqueeze(-1).expand(-1, -1, -1, num_new + 1)
    return torch.cat([prev, base], dim=-1).reshape(batch * kv_heads, capacity, num_new + 2)


# =============================================================================
# Noise (regenerate full-sequence draws, gather per chunk -- item 6)
# =============================================================================


@_profiled("gather_carried_noise")
def gather_carried_noise(
    full_noise: torch.Tensor,
    orig_pos: torch.Tensor,
    chunk_start: int,
    window_size: int,
    num_new: int,
) -> torch.Tensor:
    """Gather the global noise draws a chunk's carried-token decisions use.

    full_noise: [batch, kv_heads, L, num_global_crossings] -- the layer's
    full-sequence tensor, regenerated from the run seed inside the chunk loop.
    orig_pos: [batch, kv_heads, capacity]. Returns
    [batch, kv_heads, capacity, num_new] where entry (.., s, m) is
    full_noise[.., orig_pos[s], c_pre[s] + m], clamped inside the tensor for
    padding slots (masked downstream)."""
    batch, kv_heads, seq_len, num_crossings = full_noise.size()
    c_pre = crossings_decided_before(orig_pos, chunk_start, window_size)
    crossing_idx = c_pre.unsqueeze(-1) + torch.arange(
        num_new, device=orig_pos.device
    ).view(1, 1, 1, num_new)
    crossing_idx = torch.clamp(crossing_idx, max=num_crossings - 1)
    pos_idx = torch.clamp(orig_pos, max=seq_len - 1)
    gathered = torch.gather(
        full_noise,
        dim=2,
        index=pos_idx.unsqueeze(-1)
        .expand(-1, -1, -1, num_crossings)
        .to(torch.long),
    )
    return torch.gather(gathered, dim=3, index=crossing_idx.to(torch.long))


def slice_inchunk_noise(
    full_noise: torch.Tensor, chunk_start: int, chunk_len: int, window_size: int
) -> torch.Tensor:
    """The chunk-local noise block for in-chunk tokens: rows are the chunk's
    key positions, columns their first chunk_len // window_size global
    crossings (in-chunk tokens have zero prior crossings)."""
    num_new = chunk_len // window_size
    block = full_noise[:, :, chunk_start : chunk_start + chunk_len, :num_new]
    if block.size(-1) < num_new:  # global tail: fewer crossings exist
        block = torch.nn.functional.pad(block, (0, num_new - block.size(-1)))
    return block


def _shift_right(z: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift of int64 (torch's ``>>`` is arithmetic)."""
    return (z >> bits) & ((1 << (64 - bits)) - 1)


@functools.lru_cache(maxsize=None)
def _bf16_gumbel(device: torch.device) -> torch.distributions.Gumbel:
    """The standard bf16 Gumbel on ``device``, built once (its constants are
    device tensors: building it per draw launches a dozen kernels)."""
    return torch.distributions.Gumbel(
        torch.zeros((), dtype=torch.bfloat16, device=device), torch.ones((), dtype=torch.bfloat16, device=device)
    )


def _bf16_gumbel_difference(z: torch.Tensor) -> torch.Tensor:
    """The retrofit's gate noise (engine.sample_dms_logistic_noise under the
    default bf16 Gumbel) from 64 hashed bits: two bf16 uniforms drawn as
    torch.rand draws them (a 24-bit uniform rounded to bf16, a rounded 1
    wrapped to 0), each through the bf16 Gumbel's own transforms, then their
    difference. Its tails stop near +-8.9 (a bf16 uniform stops at 1 - 2^-8),
    where the 23-bit Logistic of the legacy stream reaches +-16."""
    gumbel = _bf16_gumbel(z.device)
    low, high = gumbel.base_dist.low, gumbel.base_dist.high
    draws = []
    for bits in (z, _shift_right(z, 32)):
        rand = ((bits & ((1 << 24) - 1)).float() * (1.0 / (1 << 24))).to(torch.bfloat16)
        rand = torch.where(rand == 1.0, torch.zeros_like(rand), rand)
        sample = low + rand * (high - low)
        for transform in gumbel.transforms:
            sample = transform(sample)
        draws.append(sample)
    return draws[0] - draws[1]


class HashNoise:
    """Counter-based Logistic noise evaluated only where a chunk reads it.

    The draw for (row, layer, head, position, crossing) is splitmix64 at
    counter ``(position << 32) | (crossing << 16) | (layer << 8) | head``
    from the row's 64-bit seed (``seed + counter * golden``, then the two
    xor-shift-multiply rounds and the final xor-shift, all wrapping int64):
    the low 23 bits give ``u = (bits + 0.5) / 2^23`` in (0, 1) with both
    endpoints excluded, and the draw is ``log(u) - log1p(-u)`` in bf16 (the
    dtype the retention functions add). A pure function of its index, so
    every chunk size, checkpoint recompute and the single-chunk evaluation
    read identical values; nothing of size L x crossings exists.
    ``shared_per_key``: the counter's crossing field is 0 at every crossing,
    so a key reads one draw at all of its crossings
    (ChunkedTrainingConfig.multi_window_noise_scheme), and the draw follows
    the retrofit's gate-noise distribution (_bf16_gumbel_difference).
    ``prompt_seeds`` / ``prompt_lengths`` ([batch]): a key before its row's
    prompt length draws from the prompt seed instead of the row's, so rows
    sharing a prompt seed draw the same noise on their prompt keys.
    """

    def __init__(
        self,
        row_seeds: torch.Tensor,
        kv_heads: int,
        num_global_crossings: int,
        shared_per_key: bool = False,
        prompt_seeds: torch.Tensor | None = None,
        prompt_lengths: torch.Tensor | None = None,
    ) -> None:
        assert row_seeds.dtype == torch.int64 and row_seeds.ndim == 1
        assert (prompt_seeds is None) == (prompt_lengths is None)
        assert prompt_seeds is None or (
            prompt_seeds.dtype == torch.int64 and prompt_seeds.size() == row_seeds.size() == prompt_lengths.size()
        )
        self.row_seeds = row_seeds
        self.kv_heads = kv_heads
        self.num_global_crossings = num_global_crossings
        self.shared_per_key = shared_per_key
        self.prompt_seeds = prompt_seeds
        self.prompt_lengths = prompt_lengths
        assert kv_heads <= 256 and num_global_crossings <= 65536

    def draw(
        self, layer_idx: int, position: torch.Tensor, crossing: torch.Tensor
    ) -> torch.Tensor:
        """position/crossing: int64 tensors broadcastable to [batch, kv_heads,
        N, M] (batch and head are broadcast in here); returns bf16."""
        assert 0 <= layer_idx < 256, layer_idx
        if self.shared_per_key:
            crossing = torch.zeros_like(crossing)
        head = torch.arange(self.kv_heads, device=position.device).view(1, -1, 1, 1)
        counter = (position << 32) | (crossing << 16) | (layer_idx << 8) | head
        seeds = self.row_seeds.view(-1, 1, 1, 1)
        if self.prompt_seeds is not None:
            seeds = torch.where(
                position < self.prompt_lengths.view(-1, 1, 1, 1), self.prompt_seeds.view(-1, 1, 1, 1), seeds
            )
        z = seeds + counter * (0x9E3779B97F4A7C15 - (1 << 64))
        z = (z ^ _shift_right(z, 30)) * (0xBF58476D1CE4E5B9 - (1 << 64))
        z = (z ^ _shift_right(z, 27)) * (0x94D049BB133111EB - (1 << 64))
        z = z ^ _shift_right(z, 31)
        if self.shared_per_key:
            return _bf16_gumbel_difference(z)
        u = ((z & ((1 << 23) - 1)).float() + 0.5) * (1.0 / (1 << 23))
        return (torch.log(u) - torch.log1p(-u)).to(torch.bfloat16)

    @_profiled("noise")
    def draws(
        self,
        layer_idx: int,
        chunk_start: int,
        chunk_len: int,
        window_size: int,
        orig_pos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(in-chunk block [batch, kv_heads, chunk_len, num_new], carried
        gather [batch, kv_heads, capacity, num_new] or None without carry),
        as slice_inchunk_noise and gather_carried_noise read a full-sequence
        tensor: the in-chunk block is zero past the last global crossing, the
        carried gather clamps its crossing index."""
        device = self.row_seeds.device
        num_new = chunk_len // window_size
        crossing = torch.arange(num_new, device=device).view(1, 1, 1, num_new)
        position = torch.arange(
            chunk_start, chunk_start + chunk_len, device=device
        ).view(1, 1, chunk_len, 1)
        if self.shared_per_key:
            # a key draws once, the same draw at every crossing: one hash per key (the
            # chunk's and the carry's in one call), repeated over the crossings
            keys = position if orig_pos is None else torch.cat(
                [position.expand(*orig_pos.shape[:2], -1, -1), orig_pos.unsqueeze(-1)], dim=2)
            once = self.draw(layer_idx, keys, crossing[..., :1]).expand(-1, -1, -1, num_new)
            inchunk = once[:, :, :chunk_len].masked_fill(crossing >= self.num_global_crossings, 0.0)
            return inchunk, None if orig_pos is None else once[:, :, chunk_len:]
        inchunk = self.draw(layer_idx, position, crossing)
        inchunk = inchunk.masked_fill(crossing >= self.num_global_crossings, 0.0)
        if orig_pos is None:
            return inchunk, None
        crossing = torch.clamp(
            crossings_decided_before(orig_pos, chunk_start, window_size).unsqueeze(-1)
            + crossing,
            max=self.num_global_crossings - 1,
        )
        return inchunk, self.draw(layer_idx, orig_pos.unsqueeze(-1), crossing)


# =============================================================================
# Chunked memory-read loss and simulated-CR counts (item 4 / M3)
# =============================================================================


@dataclass
class ChunkMemoryReadCounts:
    """Raw interaction counts for one chunk or an aggregate of chunks.

    ``post_window_reads`` is [batch, kv_heads]; the local and dense counts
    are [batch] because those causal masks are shared by all KV heads.  Keep
    the three numerators separate until after summing chunks: averaging
    per-chunk ratios biases short/final chunks and makes the logged CR depend
    on the chunk partition.
    """

    post_window_reads: torch.Tensor
    local_interactions: torch.Tensor
    dense_interactions: torch.Tensor
    post_window_reads_by_crossing: torch.Tensor | None = None

    def __post_init__(self) -> None:
        assert self.post_window_reads.ndim == 2, (
            f"post_window_reads.ndim: {self.post_window_reads.ndim} != 2"
        )
        batch = self.post_window_reads.size(0)
        expected = (batch,)
        assert self.local_interactions.size() == expected, (
            f"local_interactions: {self.local_interactions.size()} != {expected}"
        )
        assert self.dense_interactions.size() == expected, (
            f"dense_interactions: {self.dense_interactions.size()} != {expected}"
        )
        for name in (
            "post_window_reads",
            "local_interactions",
            "dense_interactions",
        ):
            assert getattr(self, name).dtype == torch.float32, (
                name,
                getattr(self, name).dtype,
            )
        if self.post_window_reads_by_crossing is not None:
            assert self.post_window_reads_by_crossing.ndim == 3
            assert self.post_window_reads_by_crossing.shape[:2] == (
                batch,
                self.post_window_reads.size(1),
            )
            assert self.post_window_reads_by_crossing.dtype == torch.float32

    @property
    def simulated_memory_reads(self) -> torch.Tensor:
        """Per-batch post-window reads, averaged over KV heads."""
        return self.post_window_reads.mean(dim=1)

    @property
    def simulated_attention_interactions(self) -> torch.Tensor:
        """Per-batch total active interactions, averaged over KV heads."""
        return self.simulated_memory_reads + self.local_interactions

    def memory_reads_loss(
        self, full_dense_interactions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the active-interaction fraction.

        On an aggregate, omit ``full_dense_interactions`` and normalize by
        the accumulated dense count.  During M5's per-chunk backward, pass
        the full-sequence dense count so summing chunk contributions recovers
        the same sequence-level normalization.
        """
        denominator = (
            self.dense_interactions
            if full_dense_interactions is None
            else full_dense_interactions
        )
        assert denominator.size() == self.dense_interactions.size(), (
            denominator.size(),
            self.dense_interactions.size(),
        )
        return self.simulated_attention_interactions / torch.clamp(
            denominator.float(), min=1.0
        )

    @property
    def per_sequence_simulated_attention_cr(self) -> torch.Tensor:
        """Per-sequence diagnostic only; do not average this for logging.

        The training log's simulated CR is a ratio of globally summed raw
        counts, not a mean of these per-sequence ratios.  Use
        :meth:`summed_interactions` and reduce both returned scalars across
        chunks, layers, and distributed workers before dividing.
        """
        return self.dense_interactions / torch.clamp(
            self.simulated_attention_interactions, min=1.0
        )

    def summed_interactions(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return scalar ``(dense, active)`` raw counts for later reduction.

        Local and dense counts are shared by every KV head, whereas
        ``post_window_reads`` already contains one count per KV head.  No
        division happens here: M5 must sum these two values across all
        chunks, gated layers, batches, and workers, then compute dense/active
        exactly once.
        """
        kv_heads = self.post_window_reads.size(1)
        dense = self.dense_interactions.sum() * kv_heads
        active = (
            self.post_window_reads.sum()
            + self.local_interactions.sum() * kv_heads
        )
        return dense, active


def aggregate_chunk_memory_read_counts(
    chunks: list[ChunkMemoryReadCounts],
) -> ChunkMemoryReadCounts:
    """Sum raw chunk counts without detaching their loss graph."""
    assert chunks, "chunks is empty"
    post_window_reads = chunks[0].post_window_reads
    local_interactions = chunks[0].local_interactions
    dense_interactions = chunks[0].dense_interactions
    crossing_reads = chunks[0].post_window_reads_by_crossing
    for chunk in chunks[1:]:
        assert chunk.post_window_reads.size() == post_window_reads.size(), (
            chunk.post_window_reads.size(),
            post_window_reads.size(),
        )
        post_window_reads = post_window_reads + chunk.post_window_reads
        local_interactions = local_interactions + chunk.local_interactions
        dense_interactions = dense_interactions + chunk.dense_interactions
        if crossing_reads is not None:
            assert chunk.post_window_reads_by_crossing is not None
            crossing_reads = crossing_reads + chunk.post_window_reads_by_crossing
        else:
            assert chunk.post_window_reads_by_crossing is None
    return ChunkMemoryReadCounts(
        post_window_reads=post_window_reads,
        local_interactions=local_interactions,
        dense_interactions=dense_interactions,
        post_window_reads_by_crossing=crossing_reads,
    )


def compute_masked_dense_causal_interactions(
    sequence_validity: torch.Tensor,
) -> torch.Tensor:
    """Dense causal interactions per batch row for an arbitrary token mask."""
    assert sequence_validity.ndim == 2, sequence_validity.size()
    assert sequence_validity.dtype == torch.bool, sequence_validity.dtype
    valid = sequence_validity.to(torch.float32)
    valid_prefix = valid.cumsum(dim=1)
    return (valid * valid_prefix).sum(dim=1)


def _straight_through_survival(log_retention: torch.Tensor) -> torch.Tensor:
    """The full-length path's hard-forward/soft-backward survival rule."""
    soft = torch.exp(log_retention.float())
    hard = (soft >= 0.5).to(soft.dtype)
    return hard - soft.detach() + soft


def _straight_through_survival_backward(grad: torch.Tensor, log_retention: torch.Tensor) -> torch.Tensor:
    """_straight_through_survival's gradient as autograd forms it: the soft term's (exp's result
    times the gradient), cast back to the input's dtype."""
    return (grad * torch.exp(log_retention.float())).to(log_retention.dtype)


def _read_count_geometry(
    sequence_validity: torch.Tensor,
    chunk_start: int,
    window_size: int,
    page_batch: int,
    chunk_len: int,
    num_new: int,
    orig_pos: torch.Tensor | None,
    carried_validity: torch.Tensor | None,
):
    """The non-differentiable half of a chunk's post-window reads: per retention value the valid
    queries it applies to, in-chunk [page_batch, chunk_len, num_new] and carried [page_batch,
    capacity, num_new + 2] (zero where the key or the crossing is not counted), the carried values'
    crossing mask and global crossing index, and the sequence's global crossings. ``orig_pos`` /
    ``carried_validity``: the carried state's [page_batch, capacity] (None without a carry).
    Returns (in_counts, num_global_crossings, None or (carried_counts, valid_crossing,
    crossing_index)); the last two are None without global crossings."""
    batch, seq_len = sequence_validity.size()
    kv_heads = page_batch // batch
    chunk_end = chunk_start + chunk_len
    valid_float = sequence_validity.to(torch.float32)
    prefix = torch.nn.functional.pad(valid_float.cumsum(dim=1), (1, 0))
    prefix_page = (
        prefix[:, None, :]
        .expand(batch, kv_heads, seq_len + 1)
        .reshape(page_batch, seq_len + 1)
    )

    def interval_counts(starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        """Valid-query count in half-open global intervals [start, end)."""
        starts = torch.clamp(starts.to(torch.long), min=0, max=seq_len)
        ends = torch.clamp(ends.to(torch.long), min=0, max=seq_len)
        starts = torch.clamp(starts, min=chunk_start, max=chunk_end)
        ends = torch.clamp(ends, min=chunk_start, max=chunk_end)
        ends = torch.maximum(ends, starts)
        flat_starts = starts.reshape(page_batch, -1)
        flat_ends = ends.reshape(page_batch, -1)
        counts = torch.gather(prefix_page, 1, flat_ends) - torch.gather(
            prefix_page, 1, flat_starts
        )
        return counts.reshape(starts.size())

    # Tokens born in this chunk.  Local crossing m is global crossing m for
    # that token; future chunks count its later query ranges after it moves
    # into the carried state.
    key_local = torch.arange(
        chunk_len, device=sequence_validity.device, dtype=torch.long
    ).view(1, chunk_len, 1)
    crossing_local = torch.arange(
        num_new, device=sequence_validity.device, dtype=torch.long
    ).view(1, 1, num_new)
    in_starts = chunk_start + key_local + (crossing_local + 1) * window_size
    in_starts = in_starts.expand(page_batch, -1, -1)
    in_counts = interval_counts(in_starts, in_starts + window_size)
    in_key_valid = (
        sequence_validity[:, chunk_start:chunk_end][:, None, :]
        .expand(batch, kv_heads, chunk_len)
        .reshape(page_batch, chunk_len)
    )
    in_counts = torch.where(
        in_key_valid[:, :, None], in_counts, torch.zeros_like(in_counts)
    )
    num_global_crossings = max(seq_len // window_size - 1, 0)
    if orig_pos is None:
        return in_counts, num_global_crossings, None

    safe_pos = torch.clamp(orig_pos, min=0, max=seq_len - 1)
    token_validity_page = (
        sequence_validity[:, None, :]
        .expand(batch, kv_heads, seq_len)
        .reshape(page_batch, seq_len)
    )
    validity = carried_validity & (orig_pos >= 0) & (orig_pos < chunk_start)
    validity = validity & torch.gather(token_validity_page, 1, safe_pos)

    c_pre = crossings_decided_before(orig_pos, chunk_start, window_size)
    grid_offset = torch.arange(
        num_new + 2, device=orig_pos.device, dtype=torch.long
    ).view(1, 1, num_new + 2)
    global_crossing = c_pre[:, :, None] + grid_offset - 2
    carried_starts = (
        orig_pos[:, :, None] + (global_crossing + 1) * window_size
    )
    carried_counts = interval_counts(
        carried_starts, carried_starts + window_size
    )
    carried_counts = torch.where(
        validity[:, :, None] & (global_crossing >= 0),
        carried_counts,
        torch.zeros_like(carried_counts),
    )
    valid_crossing = crossing_index = None
    if num_global_crossings > 0:
        valid_crossing = (
            validity[:, :, None]
            & (global_crossing >= 0)
            & (global_crossing < num_global_crossings)
        )
        crossing_index = global_crossing.clamp(
            min=0,
            max=num_global_crossings - 1,
        )
    return in_counts, num_global_crossings, (carried_counts, valid_crossing, crossing_index)


class _PostWindowReads(torch.autograd.Function):
    """A chunk's post-window reads by global crossing, [page_batch, crossings]: the in-chunk
    values' straight-through survival times their query counts summed into their first crossings,
    the carried values' scattered into their global crossings. It saves the two retention inputs
    and the carried positions and validity only; the backward rebuilds the counts, the crossing
    mask and index and the survival (_read_count_geometry, the same operations) and forms the
    gradients autograd forms through them (scatter_add_'s gather, where's mask, the counts, exp's
    result), so the values and the gradients are those of the operations run in the graph."""

    @staticmethod
    def forward(ctx, inchunk_log_retention, carried_grid, orig_pos, carried_validity, sequence_validity, chunk_start,
                window_size):
        page_batch, chunk_len, num_new = inchunk_log_retention.size()
        in_counts, num_global_crossings, carried = _read_count_geometry(
            sequence_validity, chunk_start, window_size, page_batch, chunk_len, num_new, orig_pos, carried_validity
        )
        reads = inchunk_log_retention.new_zeros((page_batch, num_global_crossings), dtype=torch.float32)
        copied_crossings = min(num_new, num_global_crossings)
        if copied_crossings > 0:
            inchunk_contributions = _straight_through_survival(inchunk_log_retention) * in_counts
            reads[:, :copied_crossings] = inchunk_contributions[:, :, :copied_crossings].sum(dim=1)
        if carried is not None and num_global_crossings > 0:
            carried_counts, valid_crossing, crossing_index = carried
            carried_contributions = _straight_through_survival(carried_grid) * carried_counts
            reads.scatter_add_(
                1,
                crossing_index.reshape(page_batch, -1),
                torch.where(
                    valid_crossing,
                    carried_contributions,
                    torch.zeros_like(carried_contributions),
                ).reshape(page_batch, -1),
            )
        ctx.save_for_backward(inchunk_log_retention, carried_grid, orig_pos, carried_validity, sequence_validity)
        ctx.chunk_start, ctx.window_size = chunk_start, window_size
        return reads

    @staticmethod
    def backward(ctx, grad):
        inchunk_log_retention, carried_grid, orig_pos, carried_validity, sequence_validity = ctx.saved_tensors
        page_batch, chunk_len, num_new = inchunk_log_retention.size()
        in_counts, num_global_crossings, carried = _read_count_geometry(
            sequence_validity, ctx.chunk_start, ctx.window_size, page_batch, chunk_len, num_new, orig_pos,
            carried_validity,
        )
        grad_inchunk = grad_carried = None
        copied_crossings = min(num_new, num_global_crossings)
        if ctx.needs_input_grad[0] and copied_crossings > 0:
            # the slice assignment's, the sum's and the slice's backward
            spread = grad.new_zeros((page_batch, chunk_len, num_new))
            spread[:, :, :copied_crossings] = grad[:, :copied_crossings].unsqueeze(1).expand(
                page_batch, chunk_len, copied_crossings
            )
            grad_inchunk = _straight_through_survival_backward(spread * in_counts, inchunk_log_retention)
        if ctx.needs_input_grad[1] and carried is not None and num_global_crossings > 0:
            carried_counts, valid_crossing, crossing_index = carried
            spread = grad.gather(1, crossing_index.reshape(page_batch, -1)).reshape(carried_counts.size())
            spread = torch.where(valid_crossing, spread, 0)
            grad_carried = _straight_through_survival_backward(spread * carried_counts, carried_grid)
        return grad_inchunk, grad_carried, None, None, None, None, None


@_profiled("memory_read_counts")
def compute_chunk_memory_read_counts(
    carried: CarriedLayerState | None,
    inchunk_log_retention: torch.Tensor,
    carried_grid: torch.Tensor | None,
    chunk_start: int,
    window_size: int,
    sequence_validity: torch.Tensor,
) -> ChunkMemoryReadCounts:
    """Count one chunk's share of the full-sequence memory-read objective.

    A cumulative retention value for key ``k`` and crossing ``c`` applies to
    queries in ``[k + (c+1)W, k + (c+2)W)``.  This function intersects each
    such range with the current query chunk and counts only valid queries.
    Carried grids include the two pre-chunk cumulative values, so ranges that
    straddle a chunk boundary are counted exactly once rather than lost.

    ``sequence_validity`` is the full [batch, sequence] token mask.  It makes
    both the active numerator and dense denominator padding-aware; M5 can
    therefore aggregate counts on device and divide only once per sequence.
    """
    assert sequence_validity.ndim == 2, sequence_validity.size()
    assert sequence_validity.dtype == torch.bool, sequence_validity.dtype
    assert sequence_validity.device == inchunk_log_retention.device, (
        sequence_validity.device,
        inchunk_log_retention.device,
    )
    batch, seq_len = sequence_validity.size()
    page_batch, chunk_len, num_new = inchunk_log_retention.size()
    assert batch > 0 and page_batch % batch == 0, (batch, page_batch)
    kv_heads = page_batch // batch
    assert window_size > 0, window_size
    assert chunk_len % window_size == 0, (chunk_len, window_size)
    assert num_new == chunk_len // window_size, (num_new, chunk_len, window_size)
    chunk_end = chunk_start + chunk_len
    assert 0 <= chunk_start < chunk_end <= seq_len, (
        chunk_start,
        chunk_end,
        seq_len,
    )

    valid_float = sequence_validity.to(torch.float32)
    prefix = torch.nn.functional.pad(valid_float.cumsum(dim=1), (1, 0))

    orig_pos = carried_validity = None
    if carried is None:
        assert carried_grid is None
        assert chunk_start == 0, chunk_start
    else:
        assert carried_grid is not None
        assert carried.keys.shape[:2] == (batch, kv_heads), (
            carried.keys.shape[:2],
            (batch, kv_heads),
        )
        assert carried.keys.device == inchunk_log_retention.device, (
            carried.keys.device,
            inchunk_log_retention.device,
        )
        capacity = carried.capacity
        assert carried_grid.size() == (page_batch, capacity, num_new + 2), (
            carried_grid.size(),
            (page_batch, capacity, num_new + 2),
        )
        orig_pos = carried.orig_pos.reshape(page_batch, capacity)
        carried_validity = carried.validity.reshape(page_batch, capacity)
    # the counts and crossing indices are rebuilt in the backward, not saved (_PostWindowReads)
    post_window_reads_by_crossing = _PostWindowReads.apply(
        inchunk_log_retention, carried_grid, orig_pos, carried_validity, sequence_validity, chunk_start,
        window_size,
    )
    num_global_crossings = post_window_reads_by_crossing.size(1)

    post_window_reads = post_window_reads_by_crossing.sum(dim=1).reshape(
        batch,
        kv_heads,
    )
    post_window_reads_by_crossing = post_window_reads_by_crossing.reshape(
        batch,
        kv_heads,
        num_global_crossings,
    )

    # Always-open local and dense causal interactions owned by this chunk's
    # queries.  Prefix counts support padding without materializing LxL masks.
    query_idx = torch.arange(
        chunk_start, chunk_end, device=sequence_validity.device, dtype=torch.long
    )
    query_valid = valid_float[:, chunk_start:chunk_end]
    dense_keys = prefix[:, query_idx + 1]
    local_start = torch.clamp(query_idx - window_size + 1, min=0)
    local_keys = dense_keys - prefix[:, local_start]
    dense_interactions = (query_valid * dense_keys).sum(dim=1)
    local_interactions = (query_valid * local_keys).sum(dim=1)
    return ChunkMemoryReadCounts(
        post_window_reads=post_window_reads.float(),
        local_interactions=local_interactions.float(),
        dense_interactions=dense_interactions.float(),
        post_window_reads_by_crossing=post_window_reads_by_crossing.float(),
    )


# =============================================================================
# Chunked attention over concat(carried, chunk) KV (item 4 continued)
# =============================================================================


def _tiled_chunked_attention(
    q_flash: torch.Tensor,
    batch: int,
    k_chunk_flat: torch.Tensor,
    v_chunk_flat: torch.Tensor,
    k_carried_flat: torch.Tensor | None,
    v_carried_flat: torch.Tensor | None,
    inchunk_log_retention: torch.Tensor,
    carried_grid: torch.Tensor | None,
    orig_pos_flat: torch.Tensor | None,
    slot_validity_flat: torch.Tensor | None,
    chunk_validity_flat: torch.Tensor,
    chunk_start: int,
    window_size: int,
    attn_scaling: float,
    soft_inchunk_log_retention: torch.Tensor | None = None,
    soft_carried_grid: torch.Tensor | None = None,
    carried_with_chunk: tuple | None = None,
    carried_stored: tuple | None = None,
):
    """The "tiled" formulation (see CHUNKED_ATTENTION_IMPLS).

    Every key gets a residue r in [0, W) and a bias table over the query band
    j = (q + r) // W in [0, num_new]. Carried slot s with a_s = chunk_start -
    orig_pos[s] = m_s W + r_s (0 <= r_s < W): the crossing a query reads
    reduces to grid[s, j + [r_s == 0]], active iff m_s + j >= 1. In-chunk key
    k = c W - r with c = ceil(k / W):
    (q - k) // W = j - c, so its table is the zero-padded in-chunk retention
    gathered at max(j - c, 0). Visibility is a per-key causal position: -1
    (valid slot), k (valid chunk key), chunk_len (invalid: never visible).
    With the soft pair (chunked_dms_attention's straight-through term) both
    tables share the layout and one kernel evaluates them. A carry stored
    flat (``carried_with_chunk``) is read as stored, every head at its own
    length: its per-slot tables are built for its valid slots only; with
    ``carried_stored`` (CarriedLayerState.stored) the kernels read each key
    and value at its row of the stores.
    """
    from atom.tiled_attention import tiled_bias_attention, tiled_straight_through_attention

    page_batch, chunk_len, gqa_factor, head_dim = q_flash.size()
    kv_heads = page_batch // batch
    num_new = chunk_len // window_size
    capacity = 0 if k_carried_flat is None else k_carried_flat.size(1)
    device = q_flash.device
    band = torch.arange(num_new + 1, device=device)  # j

    local = torch.arange(chunk_len, device=device)
    born = (local + window_size - 1) // window_size  # c

    def inchunk_table(log_retention):
        padded = torch.cat(
            [
                log_retention.new_zeros((page_batch, chunk_len, 1)),
                log_retention,
            ],
            dim=2,
        )
        return torch.gather(
            padded,
            2,
            torch.clamp(band.view(1, -1) - born.view(-1, 1), min=0)
            .unsqueeze(0)
            .expand(page_batch, chunk_len, num_new + 1),
        )

    table = inchunk_table(inchunk_log_retention)
    soft = soft_inchunk_log_retention is not None
    if soft:
        assert (soft_carried_grid is None) == (carried_grid is None)
        soft_table = inchunk_table(soft_inchunk_log_retention)
    residue = (born * window_size - local).expand(page_batch, chunk_len)
    key_pos = torch.where(
        chunk_validity_flat, local, torch.full_like(local, chunk_len)
    )
    keys, values = k_chunk_flat, v_chunk_flat
    key_limit = torch.zeros(page_batch, dtype=torch.int32, device=device)
    if capacity > 0:
        assert carried_grid is not None and orig_pos_flat is not None
        assert slot_validity_flat is not None
        flat = carried_with_chunk is not None
        # a carry stored flat: its valid slots only, in order (its rows: those slots, then the chunk's keys)
        picked = mask_slots(slot_validity_flat, carried_with_chunk[0].size(0) - page_batch * chunk_len) if flat else ...
        slots = lambda tensor: tensor[picked]
        distance = slots(chunk_start - orig_pos_flat)  # a_s, >= 1 on valid slots
        slot_residue = torch.remainder(distance, window_size)  # r_s
        quotient = torch.div(distance, window_size, rounding_mode="floor")  # m_s
        active = (quotient.unsqueeze(-1) + band) >= 1
        shifted = (slot_residue == 0).unsqueeze(-1)

        def slot_table_of(grid):
            read = _BandRead.apply(slots(grid), shifted, num_new + 1)
            return torch.where(active, read, torch.zeros_like(read))

        slot_pos = torch.where(
            slots(slot_validity_flat),
            torch.full_like(distance, -1),
            torch.full_like(distance, chunk_len),
        )
        # the slots after the last valid one are skipped as blocks
        slot_number = torch.arange(1, capacity + 1, device=device)
        key_limit = (slot_validity_flat * slot_number).amax(dim=1).to(torch.int32)
        if flat:
            # every head's valid slots (its first), then the chunk's keys, written behind them: no copy
            torch._assert_async(
                (slot_validity_flat.sum(dim=1) == key_limit).all(), "a carry's valid slots are each head's first")
            keys, values = (
                _CarryWithChunk.apply(stored, chunk)
                for stored, chunk in zip(carried_with_chunk, (k_chunk_flat, v_chunk_flat))
            )
            merge = lambda carried, chunk: torch.cat([carried, chunk.reshape(-1, *chunk.shape[2:])])
        else:
            keys = torch.cat([k_carried_flat, k_chunk_flat], dim=1)
            values = torch.cat([v_carried_flat, v_chunk_flat], dim=1)
            merge = lambda carried, chunk: torch.cat([carried, chunk], dim=1)
        if soft:
            soft_table = merge(slot_table_of(soft_carried_grid), soft_table)
        table = merge(slot_table_of(carried_grid), table)
        residue = merge(slot_residue, residue)
        key_pos = merge(slot_pos, key_pos)
    layout = dict(
        q=q_flash,
        k=keys,
        v=values,
        table=table,
        residue=residue.to(torch.int32),
        key_pos=key_pos.to(torch.int32),
        query_valid=chunk_validity_flat,
        key_limit=key_limit,
        capacity=capacity,
        window_size=window_size,
        scale=attn_scaling,
        stores=carried_stored,
    )
    if soft:
        attn_output = tiled_straight_through_attention(soft_table=soft_table, **layout)
    else:
        attn_output, _attention_lse = tiled_bias_attention(**layout)
    return attn_output.reshape(batch, kv_heads, chunk_len, gqa_factor, head_dim)


class _BandRead(torch.autograd.Function):
    """grid[..., j + shifted] for bands j in [0, bands) (shifted: [..., 1] bool, one per slot): a
    gather on the last axis whose backward builds its index again from ``shifted`` instead of
    keeping the int64 index and the grid."""

    @staticmethod
    def forward(ctx, grid, shifted, bands):
        ctx.save_for_backward(shifted)
        ctx.shape = grid.shape
        return torch.gather(grid, -1, torch.arange(bands, device=grid.device) + shifted.long())

    @staticmethod
    def backward(ctx, grad):
        (shifted,) = ctx.saved_tensors
        index = torch.arange(grad.size(-1), device=grad.device) + shifted.long()
        return grad.new_zeros(ctx.shape).scatter_add_(-1, index, grad), None, None


def _plain_chunked_attention(
    q_flash: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    batch: int,
    capacity: int,
    chunk_validity_flat: torch.Tensor,
    slot_validity_flat: torch.Tensor | None,
    attn_scaling: float,
    train_attn_kwargs: dict | None,
):
    """Causal attention over concat(carried, chunk) with validity masking
    through a BlockMask (no score_mod): the full-carry control's kernel.
    Fully masked (padded) query rows come back as zeros, outside the loss."""
    page_batch, chunk_len, gqa_factor, head_dim = q_flash.size()
    assert chunk_validity_flat.size(0) == page_batch
    assert page_batch % batch == 0
    kv_heads = page_batch // batch

    def mask_mod(b, h, q_idx, k_idx):
        query_valid = chunk_validity_flat[b, q_idx]
        k_local = torch.clamp(k_idx - capacity, min=0)
        in_chunk = (k_idx >= capacity) & (k_local <= q_idx) & chunk_validity_flat[b, k_local]
        if capacity == 0:
            return query_valid & in_chunk
        slot = torch.clamp(k_idx, max=capacity - 1)
        carried_ok = (k_idx < capacity) & slot_validity_flat[b, slot]
        return query_valid & (carried_ok | in_chunk)

    # _compile: the eager builder materialises the full [B, Q, KV] boolean
    # mask (2 GiB at 65k keys) before reducing it to blocks; the compiled
    # builder reduces in blocks. CPU (tests) keeps the eager builder.
    block_mask = create_block_mask(
        mask_mod,
        B=page_batch,
        H=None,
        Q_LEN=chunk_len,
        KV_LEN=capacity + chunk_len,
        device=q_flash.device,
        _compile=q_flash.is_cuda,
    )
    attn_output = torch.compile(flex_attention, dynamic=False)(
        query=q_flash.transpose(1, 2),
        key=keys.unsqueeze(1),
        value=values.unsqueeze(1),
        block_mask=block_mask,
        scale=attn_scaling,
        enable_gqa=True,
        **(train_attn_kwargs or {}),
    )
    return attn_output.reshape(
        batch, kv_heads, gqa_factor, chunk_len, head_dim
    ).transpose(2, 3)


@_profiled("attention")
def chunked_dms_attention(
    q_flash: torch.Tensor,
    k_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    carried: CarriedLayerState | None,
    inchunk_log_retention: torch.Tensor,
    carried_grid: torch.Tensor | None,
    chunk_start: int,
    window_size: int,
    attn_scaling: float,
    sequence_validity: torch.Tensor | None = None,
    train_attn_kwargs: dict | None = None,
    attention_impl: str = "tiled",
    soft_inchunk_log_retention: torch.Tensor | None = None,
    soft_carried_grid: torch.Tensor | None = None,
):
    """Attention for one chunk's queries over concat(carried, chunk) KV,
    with the multi-window retention penalty gathered by ORIGINAL position
    (slot != position after compaction -- the cache_multi_window bug class).

    q_flash:  [batch * kv_heads, chunk_len, gqa_factor, head_dim]
    k_chunk/v_chunk: [batch, kv_heads, chunk_len, head_dim]
    inchunk_log_retention: [P, chunk_len, chunk_len // W] from
        compute_inchunk_log_retention.
    carried_grid: [P, capacity, chunk_len // W + 2] from
        compute_carried_log_retention_grid (None iff carried is None).

    Retention gathers mirror dms_attn_train_mode exactly:
    - in-chunk key at local position k, query at local q: distance q - k;
      local window passes through; else crossing (q - k) // W - 1 indexes
      inchunk_log_retention.
    - carried slot s: distance (chunk_start + q) - orig_pos[s] (always >= 1);
      crossing c = distance // W - 1; grid index c - crossings_decided + 2
      (slots 0/1 = the two detached pre-chunk cumulatives; slot 0 is read
      only while the last decided crossing has not applied yet -- see the
      module docstring). Invalid slots -> masked.

    ``sequence_validity`` is the full [batch, sequence] token mask; invalid
    current-chunk keys and queries are masked, carried padding is always
    masked by ``carried.validity``.

    ``attention_impl`` selects the kernel formulation (CHUNKED_ATTENTION_IMPLS):
    "tiled", or "plain", exact only when both retention buffers are zero
    (asserted: the force_dense control). ``train_attn_kwargs`` are
    FlexAttention options ("plain" only).

    ``soft_inchunk_log_retention`` / ``soft_carried_grid`` (eval_rule_forward,
    "tiled" only): the straight-through pair. The value and the queries',
    keys' and values' gradient are the attention under the given retention;
    the soft retention's attention over the same queries, keys and values
    held constant adds a zero-valued term, its gradient, in the same kernel.

    Returns attn_output [batch, kv_heads, chunk_len, gqa_factor, head_dim]
    (the dms_attn_train_mode output convention).
    """
    assert attention_impl in CHUNKED_ATTENTION_IMPLS, attention_impl
    assert soft_inchunk_log_retention is None or attention_impl == "tiled"
    page_batch, chunk_len, gqa_factor, head_dim = q_flash.size()
    batch, kv_heads, chunk_len_k, head_dim_k = k_chunk.size()
    assert page_batch == batch * kv_heads, (page_batch, batch, kv_heads)
    assert chunk_len_k == chunk_len and head_dim_k == head_dim, (
        k_chunk.size(), q_flash.size()
    )
    assert chunk_len % window_size == 0, (chunk_len, window_size)
    num_new = chunk_len // window_size
    assert inchunk_log_retention.size() == (page_batch, chunk_len, num_new), (
        inchunk_log_retention.size()
    )
    if sequence_validity is None:
        chunk_validity_flat = torch.ones(
            page_batch,
            chunk_len,
            dtype=torch.bool,
            device=q_flash.device,
        )
    else:
        assert sequence_validity.ndim == 2
        assert sequence_validity.dtype == torch.bool
        assert sequence_validity.size(0) == batch
        assert sequence_validity.device == q_flash.device
        chunk_end = chunk_start + chunk_len
        assert chunk_end <= sequence_validity.size(1), (
            chunk_end,
            sequence_validity.size(1),
        )
        chunk_validity_flat = (
            sequence_validity[:, chunk_start:chunk_end, None]
            .expand(batch, chunk_len, kv_heads)
            .permute(0, 2, 1)
            .reshape(page_batch, chunk_len)
        )

    k_chunk_flat = k_chunk.reshape(page_batch, chunk_len, head_dim)
    v_chunk_flat = v_chunk.reshape(page_batch, chunk_len, head_dim)
    if carried is None:
        assert carried_grid is None
        assert chunk_start == 0, chunk_start
        capacity = 0
    else:
        assert carried_grid is not None
        capacity = carried.capacity
        assert carried_grid.size() == (page_batch, capacity, num_new + 2), (
            carried_grid.size()
        )
        k_carried_flat = carried.keys.reshape(page_batch, capacity, head_dim)
        v_carried_flat = carried.values.reshape(page_batch, capacity, head_dim)
        orig_pos_flat = carried.orig_pos.reshape(page_batch, capacity)
        validity_flat = carried.validity.reshape(page_batch, capacity)

    if attention_impl == "plain":
        assert carried is None or carried.with_chunk is None, "plain reads a padded carry"
        assert not inchunk_log_retention.requires_grad and not (
            carried_grid is not None and carried_grid.requires_grad
        ), "plain: retention buffers must be gradient-free (force_dense)"
        assert not inchunk_log_retention.any() and (
            carried_grid is None or not carried_grid.any()
        ), "plain: retention buffers must be zero (force_dense)"
        return _plain_chunked_attention(
            q_flash=q_flash,
            batch=batch,
            keys=(
                k_chunk_flat if capacity == 0
                else torch.cat([k_carried_flat, k_chunk_flat], dim=1)
            ),
            values=(
                v_chunk_flat if capacity == 0
                else torch.cat([v_carried_flat, v_chunk_flat], dim=1)
            ),
            capacity=capacity,
            chunk_validity_flat=chunk_validity_flat,
            slot_validity_flat=validity_flat if capacity > 0 else None,
            attn_scaling=attn_scaling,
            train_attn_kwargs=train_attn_kwargs,
        )

    return _tiled_chunked_attention(
        q_flash=q_flash,
        batch=batch,
        k_chunk_flat=k_chunk_flat,
        v_chunk_flat=v_chunk_flat,
        k_carried_flat=k_carried_flat if capacity > 0 else None,
        v_carried_flat=v_carried_flat if capacity > 0 else None,
        inchunk_log_retention=inchunk_log_retention,
        carried_grid=carried_grid,
        orig_pos_flat=orig_pos_flat if capacity > 0 else None,
        slot_validity_flat=validity_flat if capacity > 0 else None,
        chunk_validity_flat=chunk_validity_flat,
        chunk_start=chunk_start,
        window_size=window_size,
        attn_scaling=attn_scaling,
        soft_inchunk_log_retention=soft_inchunk_log_retention,
        soft_carried_grid=soft_carried_grid,
        carried_with_chunk=carried.with_chunk if capacity > 0 else None,
        carried_stored=carried.stored if capacity > 0 else None,
    )


# =============================================================================
# Boundary compaction (item 7)
# =============================================================================


@dataclass
class CarryCandidates:
    """Detached candidate state before stable compaction at a chunk boundary.

    Slots are ``concat(previous carry, finishing chunk)``.  ``keep`` is the
    semantic epsilon decision; it intentionally remains separate from
    physical packing so M5 can collect every layer's device-side counts,
    perform one amortized host sync, and choose a shared compile bucket.
    """

    keys: torch.Tensor
    values: torch.Tensor
    validity: torch.Tensor
    orig_pos: torch.Tensor
    log_retention: torch.Tensor
    log_retention_prev: torch.Tensor
    keep: torch.Tensor
    previous_capacity: int
    grad_carry: bool = False
    scorer_accum: torch.Tensor | None = None
    scorer_accum_prev: torch.Tensor | None = None
    key_bias: torch.Tensor | None = None
    eval_log_retention: torch.Tensor | None = None
    eval_log_retention_prev: torch.Tensor | None = None
    # set where the keys and values were released (sweep_layer_boundary): those
    # of the entering slots the boundary dropped, in the dropped mask's order
    # (None each when no record keeps them)
    dropped_kv: tuple | None = None
    # a sweep over a carry stored flat: the (keys, values) the attention read
    # (CarriedLayerState.with_chunk: the carry's valid slots packed, then the
    # chunk's keys of every head); keys and values above are then placeholders
    flat_kv: tuple | None = None
    # a sweep's boundary, its host read (boundary_counts): the slots it keeps,
    # those of them from the finishing chunk, the entering slots it drops
    counts: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        batch, kv_heads, slots, _head_dim = self.keys.size()
        assert self.values.size() == self.keys.size(), (
            self.values.size(),
            self.keys.size(),
        )
        _check_scorer_accum(self.scorer_accum, self.scorer_accum_prev, self.keys)
        _check_carry_extras(self, (batch, kv_heads, slots))
        expected = (batch, kv_heads, slots)
        for name in (
            "validity",
            "orig_pos",
            "log_retention",
            "log_retention_prev",
            "keep",
        ):
            assert getattr(self, name).size() == expected, (
                name,
                getattr(self, name).size(),
                expected,
            )
        assert self.validity.dtype == torch.bool, self.validity.dtype
        assert self.keep.dtype == torch.bool, self.keep.dtype
        assert self.orig_pos.dtype == torch.long, self.orig_pos.dtype
        assert self.log_retention.dtype == torch.float32
        assert self.log_retention_prev.dtype == torch.float32
        assert 0 <= self.previous_capacity <= slots, (
            self.previous_capacity,
            slots,
        )
        torch._assert_async(
            ~torch.any(self.keep & ~self.validity),
            "invalid carry candidate selected",
        )
        if not self.grad_carry:
            for name in (
                "keys",
                "values",
                "log_retention",
                "log_retention_prev",
            ):
                assert not getattr(self, name).requires_grad, (
                    f"candidate {name} must be detached"
                )

    @property
    def slot_count(self) -> int:
        return self.keys.size(2)

    @property
    def survivor_counts(self) -> torch.Tensor:
        """Per batch/KV-head survivor counts, kept on device."""
        return self.keep.sum(dim=2)

    @property
    def dropped(self) -> torch.Tensor:
        return self.validity & ~self.keep

    @property
    def dropped_counts(self) -> torch.Tensor:
        """Per batch/KV-head dropped counts, kept on device."""
        return self.dropped.sum(dim=2)

    def kv_at(self, selection: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(keys, values) [count, head_dim] of the ``count`` slots
        ``selection`` holds ([batch, kv_heads, the first slots]), in its order."""
        width, slots = selection.size(2), mask_slots(selection, count)
        if self.flat_kv is None:
            return self.keys[:, :, :width][slots], self.values[:, :, :width][slots]
        chunk = self.validity[:, :, self.previous_capacity :]
        first = self.flat_kv[0].size(0) - chunk.numel()
        rows = torch.cat([
            packed_rows(self.validity[:, :, : self.previous_capacity]),
            first + torch.arange(chunk.numel(), device=chunk.device).view(chunk.shape),
        ], dim=2)[:, :, :width][slots]
        return self.flat_kv[0][rows], self.flat_kv[1][rows]


@dataclass
class PackedCarryCandidates:
    """A stable-packed candidate subset plus its pre-pack source slots."""

    state: CarriedLayerState
    source_slots: torch.Tensor

    def __post_init__(self) -> None:
        assert self.source_slots.size() == self.state.validity.size(), (
            self.source_slots.size(),
            self.state.validity.size(),
        )
        assert self.source_slots.dtype == torch.long, self.source_slots.dtype
        assert self.source_slots.device == self.state.keys.device


@_profiled("carry_candidates")
def build_carry_candidates(
    carried: CarriedLayerState | None,
    k_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    inchunk_log_retention: torch.Tensor,
    carried_grid: torch.Tensor | None,
    chunk_start: int,
    window_size: int,
    sequence_validity: torch.Tensor,
    epsilon: float,
    detach: bool = True,
    scorer_accum: tuple[torch.Tensor, torch.Tensor] | None = None,
    key_bias: torch.Tensor | None = None,
    eval_retention: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    concat_kv: bool = True,
    memory_carry: bool = False,
) -> CarryCandidates:
    """Build next-boundary candidates and their semantic epsilon keep mask.

    ``concat_kv`` False (mw reverse recompute): the candidates' keys and
    values are zero-stride placeholders, never a concatenated copy. Over a
    carry stored flat they are the ones the attention read, as stored
    (CarryCandidates.flat_kv).

    ``scorer_accum`` (carried_scorer_grad): the (base, prev) accumulators of
    the candidate slots from scorer_query_accumulators, carried unchanged.
    ``key_bias`` (multi_window_key_gate): the chunk tokens' key-side keep
    logits [batch, kv_heads, chunk_len], appended to the carried ones.
    ``eval_retention`` (memory-reads hinge): the evaluation rule's (in-chunk
    retention, carried grid), reduced exactly like the noisy pair; a token
    the evaluation rule still keeps (applied retention >= log 0.5, its hard
    survival) is kept whatever epsilon says, so its later evaluation-rule
    reads are counted as the full-length fold counts them. ``memory_carry``
    (eval_rule_forward, with ``eval_retention``): at epsilon 1/2 the carry is
    the memory exactly, a token older than the window kept iff its
    evaluation-rule retention is at or above log 1/2 (the inference cache's
    eviction rule, the same comparison), the noisy retention not consulted;
    below 1/2 the memory plus the keys it evicted whose noisy retention is at
    or above epsilon (their soft gradient).

    A decision made at position ``j`` only applies starting at ``j + W``.
    Therefore compaction tests the cumulative retention *applicable at the
    next chunk's first query*: ``r_base`` when the token's boundary is aligned
    there, otherwise ``r_prev``.  Testing the newest pending ``r_base`` in the
    latter case would evict a token up to ``W-1`` queries too early.

    Valid tokens younger than ``W`` at the boundary are always kept because
    they remain inside the next chunk's always-open local window.  For older
    tokens, epsilon is inclusive: drop iff ``exp(applied_R) < epsilon``.
    ``epsilon=0`` is exact full carry.
    """
    assert k_chunk.ndim == 4, k_chunk.size()
    batch, kv_heads, chunk_len, _head_dim = k_chunk.size()
    assert v_chunk.size() == k_chunk.size(), (v_chunk.size(), k_chunk.size())
    assert window_size > 0 and chunk_len % window_size == 0, (
        chunk_len,
        window_size,
    )
    assert chunk_start >= 0 and chunk_start % window_size == 0, chunk_start
    assert sequence_validity.ndim == 2 and sequence_validity.dtype == torch.bool
    assert sequence_validity.size(0) == batch, (
        sequence_validity.size(),
        batch,
    )
    chunk_end = chunk_start + chunk_len
    assert chunk_end <= sequence_validity.size(1), (
        chunk_end,
        sequence_validity.size(1),
    )
    assert sequence_validity.device == k_chunk.device
    assert inchunk_log_retention.device == k_chunk.device
    page_batch = batch * kv_heads
    num_new = chunk_len // window_size
    assert inchunk_log_retention.size() == (page_batch, chunk_len, num_new), (
        inchunk_log_retention.size(),
        (page_batch, chunk_len, num_new),
    )
    epsilon = float(epsilon)
    assert math.isfinite(epsilon) and 0.0 <= epsilon <= 0.5, epsilon

    maybe_detach = (
        (lambda tensor: tensor.detach())
        if detach
        else (lambda tensor: tensor)
    )
    local_idx = torch.arange(chunk_len, device=k_chunk.device, dtype=torch.long)
    new_pos = (
        torch.arange(chunk_start, chunk_end, device=k_chunk.device)
        .view(1, 1, chunk_len)
        .expand(batch, kv_heads, chunk_len)
    )
    new_validity = (
        sequence_validity[:, chunk_start:chunk_end, None]
        .expand(batch, chunk_len, kv_heads)
        .permute(0, 2, 1)
    )

    # Latest and second-latest cumulative decisions made by the finishing
    # chunk for each new token.  The previous value is unread when last_m=0;
    # duplicating r_base there gives a deterministic placeholder.
    last_m = (chunk_len - 1 - local_idx) // window_size
    previous_m = torch.clamp(last_m - 1, min=0)

    def chunk_boundary_retention(retention: torch.Tensor):
        inchunk_page = retention.reshape(page_batch, chunk_len, num_new)
        latest = inchunk_page.gather(
            2,
            last_m.view(1, chunk_len, 1).expand(page_batch, -1, -1),
        ).squeeze(2).reshape(batch, kv_heads, chunk_len)
        previous = inchunk_page.gather(
            2,
            previous_m.view(1, chunk_len, 1).expand(page_batch, -1, -1),
        ).squeeze(2).reshape(batch, kv_heads, chunk_len)
        return latest, previous

    new_r, new_r_prev = chunk_boundary_retention(inchunk_log_retention)
    eval_base = eval_prev = None
    if eval_retention is not None:
        eval_base, eval_prev = (
            value.detach().float()
            for value in chunk_boundary_retention(eval_retention[0])
        )
    new_key_bias = None if key_bias is None else maybe_detach(key_bias)
    assert new_key_bias is None or new_key_bias.size() == (batch, kv_heads, chunk_len)

    previous_capacity = 0
    flat_kv = None
    if carried is None:
        assert carried_grid is None
        assert chunk_start == 0, chunk_start
        keys = maybe_detach(k_chunk)
        values = maybe_detach(v_chunk)
        validity = new_validity
        orig_pos = new_pos
        r_base = maybe_detach(new_r.float())
        r_prev = maybe_detach(new_r_prev.float())
    else:
        assert carried.keys.shape[:2] == (batch, kv_heads), (
            carried.keys.shape[:2],
            (batch, kv_heads),
        )
        assert carried.keys.device == k_chunk.device
        previous_capacity = carried.capacity
        assert carried_grid is not None
        assert carried_grid.size() == (
            page_batch,
            previous_capacity,
            num_new + 2,
        ), carried_grid.size()
        old_r = carried_grid[:, :, -1].reshape(
            batch, kv_heads, previous_capacity
        )
        old_r_prev = carried_grid[:, :, -2].reshape(
            batch, kv_heads, previous_capacity
        )
        assert not concat_kv or carried.stored is None, "a carry read from its stores has no keys of its own"
        if concat_kv and carried.with_chunk is not None:
            flat_kv, concat_kv = tuple(maybe_detach(tensor) for tensor in carried.with_chunk), False
        elif concat_kv:
            keys = torch.cat([maybe_detach(carried.keys), maybe_detach(k_chunk)], dim=2)
            values = torch.cat([maybe_detach(carried.values), maybe_detach(v_chunk)], dim=2)
        validity = torch.cat([carried.validity, new_validity], dim=2)
        orig_pos = torch.cat([carried.orig_pos, new_pos], dim=2)
        r_base = torch.cat(
            [maybe_detach(old_r), maybe_detach(new_r.float())], dim=2
        )
        r_prev = torch.cat(
            [maybe_detach(old_r_prev), maybe_detach(new_r_prev.float())], dim=2
        )
        if new_key_bias is not None:
            assert carried.key_bias is not None, "a key-gate carry holds key_bias"
            new_key_bias = torch.cat([maybe_detach(carried.key_bias), new_key_bias], dim=2)
        if eval_base is not None:
            eval_grid = eval_retention[1]
            assert eval_grid is not None and eval_grid.size() == carried_grid.size()
            assert carried.eval_log_retention is not None, "a hinge carry holds the evaluation rule's retention"
            eval_grid = eval_grid.detach().float()
            eval_base = torch.cat(
                [eval_grid[:, :, -1].reshape(batch, kv_heads, previous_capacity), eval_base], dim=2
            )
            eval_prev = torch.cat(
                [eval_grid[:, :, -2].reshape(batch, kv_heads, previous_capacity), eval_prev], dim=2
            )

    age_at_boundary = chunk_end - orig_pos
    torch._assert_async(
        ~torch.any(validity & (age_at_boundary <= 0)),
        "valid carry candidate is not before the next chunk",
    )
    aligned = age_at_boundary.remainder(window_size) == 0
    applied_retention = torch.where(aligned, r_base, r_prev).detach()
    assert not memory_carry or eval_base is not None, "memory_carry needs the evaluation rule's retention"
    if epsilon == 0.0:
        keep = validity
    else:
        keep_by_retention = applied_retention >= math.log(epsilon)
        if eval_base is not None:
            memory = torch.where(aligned, eval_base, eval_prev) >= math.log(0.5)
            keep_by_retention = memory if memory_carry and epsilon == 0.5 else keep_by_retention | memory
        keep = validity & (
            (age_at_boundary < window_size) | keep_by_retention
        )
    if not concat_kv:
        keys = values = kv_placeholder(validity, k_chunk)
    return CarryCandidates(
        keys=keys,
        values=values,
        validity=validity,
        orig_pos=orig_pos.long(),
        log_retention=r_base.float(),
        log_retention_prev=r_prev.float(),
        keep=keep,
        previous_capacity=previous_capacity,
        grad_carry=not detach,
        scorer_accum=None if scorer_accum is None else scorer_accum[0],
        scorer_accum_prev=None if scorer_accum is None else scorer_accum[1],
        key_bias=new_key_bias,
        eval_log_retention=eval_base,
        eval_log_retention_prev=eval_prev,
        flat_kv=flat_kv,
    )


def required_packed_capacity(selection: torch.Tensor) -> torch.Tensor:
    """Device scalar maximum selected slots over batch/KV-head rows."""
    assert selection.ndim == 3 and selection.dtype == torch.bool, selection.size()
    return selection.sum(dim=2).amax()


def boundary_counts(candidates: CarryCandidates) -> torch.Tensor:
    """[4] int64 on the device, for one host read: a sweep's boundary's
    required_packed_capacity and the counts of CarryCandidates.counts (the
    slots it keeps, those of them from the finishing chunk, the entering
    slots it drops)."""
    entering = candidates.previous_capacity
    return torch.stack([
        required_packed_capacity(candidates.keep), candidates.keep.sum(), candidates.keep[:, :, entering:].sum(),
        candidates.dropped[:, :, :entering].sum(),
    ])


def bucket_carried_capacity(
    required_survivors: int,
    next_chunk_len: int,
    bucket_size: int,
) -> int:
    """Pad ``survivors + next chunk`` to a fixed attention-KV bucket."""
    assert required_survivors >= 0, required_survivors
    assert next_chunk_len > 0, next_chunk_len
    assert bucket_size > 0, bucket_size
    required_total = required_survivors + next_chunk_len
    bucket_total = (
        (required_total + bucket_size - 1) // bucket_size
    ) * bucket_size
    return bucket_total - next_chunk_len


@_profiled("pack_carry")
def pack_carry_candidates(
    candidates: CarryCandidates,
    selection: torch.Tensor,
    capacity: int,
    flat: bool = False,
    count: int | None = None,
) -> PackedCarryCandidates:
    """Stable-pack a candidate subset and validity-pad to ``capacity``.
    ``flat`` (a sweep): the keys and values are packed without padding, every
    head its own count (CarriedLayerState.packed_kv), never a rectangle
    padded to the largest head; ``count``: the selected slots (the caller's
    host read).

    ``capacity`` is selected by M5 after its single cross-layer host sync.
    The asynchronous assertion catches an undersized bucket without adding a
    per-layer synchronous ``.item()`` to the production path.
    """
    assert selection.size() == candidates.validity.size(), (
        selection.size(),
        candidates.validity.size(),
    )
    assert selection.dtype == torch.bool
    torch._assert_async(
        ~torch.any(selection & ~candidates.validity),
        "invalid carry candidate selected for packing",
    )
    assert capacity >= 0, capacity
    assert flat or candidates.flat_kv is None, "candidates over a carry stored flat pack flat"
    counts = selection.sum(dim=2)
    torch._assert_async(
        torch.all(counts <= capacity),
        "carry compaction capacity is smaller than a selected row",
    )
    batch, kv_heads, slots = selection.size()
    rank = selection.to(torch.long).cumsum(dim=2) - 1
    dummy = capacity
    scatter_idx = torch.where(
        selection,
        torch.clamp(rank, min=0, max=capacity),
        torch.full_like(rank, dummy),
    )
    source = torch.zeros(
        batch,
        kv_heads,
        capacity + 1,
        dtype=torch.long,
        device=selection.device,
    )
    slot_idx = (
        torch.arange(slots, device=selection.device)
        .view(1, 1, slots)
        .expand(batch, kv_heads, slots)
    )
    source.scatter_(2, scatter_idx, slot_idx)
    source = source[:, :, :capacity]
    packed_validity = (
        torch.arange(capacity, device=selection.device).view(1, 1, capacity)
        < counts[:, :, None]
    )

    def gather_tokens(tensor: torch.Tensor) -> torch.Tensor:
        index = source
        for _ in range(tensor.ndim - 3):
            index = index.unsqueeze(-1)
        index = index.expand(*source.size(), *tensor.shape[3:])
        gathered = torch.gather(tensor, 2, index)
        valid = packed_validity
        for _ in range(tensor.ndim - 3):
            valid = valid.unsqueeze(-1)
        return torch.where(valid, gathered, torch.zeros_like(gathered))

    placeholder = kv_placeholder(packed_validity, candidates.keys)
    state = CarriedLayerState(
        keys=placeholder if flat else gather_tokens(candidates.keys),
        values=placeholder if flat else gather_tokens(candidates.values),
        packed_kv=candidates.kv_at(selection, count) if flat else None,
        validity=packed_validity,
        orig_pos=gather_tokens(candidates.orig_pos),
        log_retention=gather_tokens(candidates.log_retention).float(),
        log_retention_prev=gather_tokens(
            candidates.log_retention_prev
        ).float(),
        grad_carry=candidates.grad_carry,
        scorer_accum=(
            None if candidates.scorer_accum is None
            else gather_tokens(candidates.scorer_accum)
        ),
        scorer_accum_prev=(
            None if candidates.scorer_accum_prev is None
            else gather_tokens(candidates.scorer_accum_prev)
        ),
        **{
            name: None if getattr(candidates, name) is None else gather_tokens(getattr(candidates, name))
            for name in ("key_bias", "eval_log_retention", "eval_log_retention_prev")
        },
    )
    return PackedCarryCandidates(
        state=state,
        source_slots=torch.where(
            packed_validity, source, torch.zeros_like(source)
        ),
    )


def compact_carried_state(
    candidates: CarryCandidates,
    capacity: int,
    append_only: bool = False,
    flat: bool = False,
) -> CarriedLayerState:
    """Stable-pack semantic survivors into the chosen physical bucket
    (``flat``: pack_carry_candidates', the survivors counted in
    candidates.counts).

    ``append_only`` (the full-carry control, every candidate kept, capacity
    equal to the slot count): the packing gather is the identity and its
    validity pad empty, so the concatenated candidates ARE the packed state;
    return them instead of a third full copy of the carry."""
    if append_only and capacity == candidates.slot_count:
        assert not flat, "append_only: the full-carry control's padded carry"
        return CarriedLayerState(
            keys=candidates.keys,
            values=candidates.values,
            validity=candidates.validity,
            orig_pos=candidates.orig_pos,
            log_retention=candidates.log_retention,
            log_retention_prev=candidates.log_retention_prev,
            grad_carry=candidates.grad_carry,
            scorer_accum=candidates.scorer_accum,
            scorer_accum_prev=candidates.scorer_accum_prev,
            key_bias=candidates.key_bias,
            eval_log_retention=candidates.eval_log_retention,
            eval_log_retention_prev=candidates.eval_log_retention_prev,
        )
    count = candidates.counts[0] if flat else None
    return pack_carry_candidates(candidates, candidates.keep, capacity, flat, count).state


# =============================================================================
# Exact gradient through the mw carry (ChunkedTrainingConfig.exact_carry_gradient)
# =============================================================================
#
# The no-grad sweep compacts as training does. Boundary b produces carry b
# from the candidates concat(carry b - 1, chunk b - 1); its record keeps
# carry b without keys and values, the keep decision, and the keys, values
# and key-side keep logits of carry b - 1's tokens it dropped. Every carried
# token's keys and values are thus stored once: in the final carry or at the
# boundary that dropped it; the records' own per-slot values are held once
# too (ExactCarryRecords). The reverse pass rebuilds carry b - 1 from carry b
# and record b and reads it through accumulating leaves (_AccumulatingCarry).
# Carry b's accumulated gradients then reach chunk b - 1 three ways: a kept
# token's key and value gradients move to carry b - 1's accumulators
# (exact_carry_transfer); a new token's reach the chunk's own keys and values;
# and the retention pair and key-side keep logits of every slot enter the
# candidates' graph (exact_carry_injection), which chains the retention
# through the chunk's crossings into carry b - 1's entering retention. The
# injection saves only indices, masks and the accumulators (_InjectAtSlots).


@dataclass
class ExactCarryRecord:
    """One layer at one boundary of the sweep: the carry the boundary
    produced without its keys and values (orig_pos as int32), the candidates'
    keep decision, and the entering carry's tokens the boundary dropped
    (``dropped`` [batch, kv_heads, entering capacity]; their keys, values and
    key-side keep logits flattened in that mask's order)."""

    orig_pos: torch.Tensor
    validity: torch.Tensor
    log_retention: torch.Tensor
    log_retention_prev: torch.Tensor
    keep: torch.Tensor
    dropped: torch.Tensor
    dropped_keys: torch.Tensor | None
    dropped_values: torch.Tensor | None
    dropped_key_bias: torch.Tensor | None
    # the produced carry's evaluation-rule retention pair (eval_rule_forward)
    eval_log_retention: torch.Tensor | None = None
    eval_log_retention_prev: torch.Tensor | None = None
    # ExactCarryRecords, a stored record: the slots whose retention values the
    # next boundary's carry holds, and its masks' slot counts (the masks as bits)
    same: torch.Tensor | None = None
    sizes: dict | None = None
    # the sweep's host read of the boundary (CarryCandidates.counts): the
    # produced carry's valid slots, those of them taken from the finishing
    # chunk, the entering carry's tokens dropped; the reverse pass's gathers
    # of those slots are sized by them, never by reading a mask back
    counts: tuple[int, int, int] | None = None


@dataclass
class ExactCarryGrads:
    """The fp32 accumulators of one rebuilt carry's leaves: the key-side keep
    logit and the retention pair per slot, the keys and values packed (each
    head its own count: slot [b, h, s] is row rows[b, h, s], -1 on padding).
    ``new_slots`` (exact_carry_compact): the keys' and values' rows are only
    those of the slots this mask holds, in its order. Keys and values None:
    a shared-prompt row's carry, whose key and value gradients go to the
    accumulators of the tokens' origin (exact_carry_leaves' kv_routes)."""

    keys: torch.Tensor | None
    values: torch.Tensor | None
    key_bias: torch.Tensor | None
    log_retention: torch.Tensor
    log_retention_prev: torch.Tensor
    rows: torch.Tensor | None = None
    new_slots: torch.Tensor | None = None


@_profiled("exact_carry")
def exact_carry_record(
    candidates: list[CarryCandidates], carried: list[CarriedLayerState], kv: bool = True
) -> list[ExactCarryRecord]:
    """The sweep's record of one boundary from its detached candidates and
    the compacted carry they produced (``kv`` False: without the dropped
    tokens' keys, values and key-side keep logits)."""
    records = []
    for candidate, state in zip(candidates, carried):
        entering = candidate.previous_capacity
        dropped = candidate.validity[:, :, :entering] & ~candidate.keep[:, :, :entering]
        keys = values = None
        if kv and candidate.dropped_kv is not None:
            keys, values = candidate.dropped_kv
            assert keys is not None, "the candidates' keys and values were released without the dropped tokens'"
        elif kv:
            keys, values = candidate.kv_at(dropped, candidate.counts[2])
        records.append(ExactCarryRecord(
            orig_pos=state.orig_pos.int(),
            validity=state.validity,
            log_retention=state.log_retention,
            log_retention_prev=state.log_retention_prev,
            keep=candidate.keep,
            dropped=dropped,
            dropped_keys=keys,
            dropped_values=values,
            dropped_key_bias=(
                None if candidate.key_bias is None or not kv
                else candidate.key_bias[:, :, :entering][mask_slots(dropped, candidate.counts[2])]
            ),
            eval_log_retention=state.eval_log_retention,
            eval_log_retention_prev=state.eval_log_retention_prev,
            counts=candidate.counts,
        ))
    return records


_RECORD_SLOT_FIELDS = (
    "orig_pos", "log_retention", "log_retention_prev", "eval_log_retention", "eval_log_retention_prev"
)


_RECORD_MASKS = ("validity", "keep", "dropped", "same")


def _mask_bits(mask: torch.Tensor) -> torch.Tensor:
    """[..., n] bool as [..., ceil(n / 8)] uint8."""
    bits = torch.nn.functional.pad(mask, (0, -mask.size(-1) % 8)).unflatten(-1, (-1, 8)).to(torch.uint8)
    return (bits << torch.arange(8, dtype=torch.uint8, device=mask.device)).sum(dim=-1, dtype=torch.uint8)


def _bits_mask(bits: torch.Tensor, size: int) -> torch.Tensor:
    """_mask_bits' inverse."""
    shifts = torch.arange(8, dtype=torch.uint8, device=bits.device)
    return ((bits.unsqueeze(-1) >> shifts) & 1).bool().flatten(-2)[..., :size]


def _next_carry_slots(record: ExactCarryRecord, following: ExactCarryRecord) -> tuple[torch.Tensor, torch.Tensor]:
    """(kept, slot) per slot of a carry: whether the next boundary
    (following) kept it, and the slot it took in the carry that produced."""
    entering = record.validity.size(2)
    return following.keep[:, :, :entering], (following.keep.long().cumsum(dim=2)[:, :, :entering] - 1).clamp(min=0)


def _record_stores(record: ExactCarryRecord, following: ExactCarryRecord | None) -> tuple:
    """(same, the slots whose position a stored record holds, those whose
    retention values it holds): the valid ones, without those the next carry
    holds (same: the slots whose retention values it holds bit for bit)."""
    valid = record.validity
    if following is None or not valid.size(2) or not following.validity.size(2):
        return None, valid, valid
    kept, slot = _next_carry_slots(record, following)
    same = kept
    for name in _RECORD_SLOT_FIELDS[1:]:
        tensor = getattr(record, name)
        if tensor is not None:  # bit for bit: fp32 read as int32
            same = same & (tensor.view(torch.int32) == getattr(following, name).gather(2, slot).view(torch.int32))
    return same, valid & ~kept, valid & ~same


def _stored_record(record: ExactCarryRecord, stores: tuple, counts: tuple[int, int]) -> ExactCarryRecord:
    """A record as ExactCarryRecords holds it: its masks as bits, its
    per-slot values for the slots that need them (``stores``:
    _record_stores'; ``counts``: its two masks' slots, the caller's host
    read)."""
    valid = record.validity
    same, *masks = stores
    fields = {}
    for name in _RECORD_SLOT_FIELDS:
        tensor = getattr(record, name)
        if tensor is not None:
            torch._assert_async(~tensor.masked_fill(valid, 0).any(), "a carry's padding slots hold zeros")
            which = 0 if name == "orig_pos" else 1
            fields[name] = tensor[mask_slots(masks[which], counts[which])]
    masks = {name: valid if name == "validity" else same if name == "same" else getattr(record, name)
             for name in _RECORD_MASKS}
    return dataclasses.replace(
        record, sizes={name: mask.size(2) for name, mask in masks.items() if mask is not None},
        **{name: None if mask is None else _mask_bits(mask) for name, mask in masks.items()}, **fields,
    )


def _padded_record(record: ExactCarryRecord, following: ExactCarryRecord | None) -> ExactCarryRecord:
    """_stored_record's inverse (following: the next boundary's record, padded)."""
    if record.sizes is None:
        return record
    masks = {name: _bits_mask(getattr(record, name), size) for name, size in record.sizes.items()}
    valid, same = masks["validity"], masks.pop("same", None)
    record = dataclasses.replace(record, same=None, sizes=None, **masks)
    if same is not None:
        kept, slot = _next_carry_slots(record, following)
    fields = {}
    for name in _RECORD_SLOT_FIELDS:
        tensor = getattr(record, name)
        if tensor is None:
            continue
        held = None if same is None else kept if name == "orig_pos" else same
        fields[name] = tensor.new_zeros(valid.shape).masked_scatter_(valid if held is None else valid & ~held, tensor)
        if held is not None:
            fields[name] = torch.where(held, getattr(following, name).gather(2, slot), fields[name])
    return dataclasses.replace(record, **fields)


class ExactCarryRecords:
    """Boundary -> its layers' records, a sweep's store. A carry is padded to
    its largest head and most of a carry's tokens enter the next one, so a
    stored record holds its masks as bits and its per-slot values once: for
    its valid slots (every head its own count), without the position of a
    token the next boundary kept and without the retention values the next
    carry holds bit for bit (a token whose crossings are all decided keeps
    them). Reading a boundary builds its padded record again (zeros on
    padding, as the compaction pads) from the next one's; the last two
    boundaries read stay padded, the two a reverse step works between (and
    the last one set, until the next is).
    ``parent``: the boundaries looked up there when not set here (a row's
    records after the shared prefix's)."""

    def __init__(self, parent: "ExactCarryRecords | None" = None) -> None:
        self.stored, self.padded, self.counts, self.parent = {}, {}, {}, parent

    def _hold(self, boundary: int, records: list[ExactCarryRecord], others: int) -> None:
        rest = [b for b in self.padded if b != boundary]
        for other in rest[: len(rest) - others]:
            if self.stored[other] is None:
                self.stored[other] = [_stored_record(record, _record_stores(record, None), (record.counts[0],) * 2)
                                      for record in self.padded[other]]
            del self.padded[other]
        self.padded[boundary] = records

    def __setitem__(self, boundary: int, records: list[ExactCarryRecord]) -> None:
        if boundary - 1 in self.padded:
            previous = self.padded[boundary - 1]
            stores = [_record_stores(record, following) for record, following in zip(previous, records)]
            # the slots every layer stores, counted in one host read for the boundary
            counts = torch.stack([torch.stack([positions.sum(), values.sum()]) for _same, positions, values in stores])
            self.stored[boundary - 1] = [
                _stored_record(*args) for args in zip(previous, stores, counts.tolist())
            ]
        self.stored[boundary] = None  # held padded: stored when the next boundary is set or it is let go
        # [layers, batch, kv_heads]: the carry's tokens, the entering carry's tokens dropped
        self.counts[boundary] = tuple(
            torch.stack([getattr(record, name).sum(dim=2) for record in records]) for name in ("validity", "dropped"))
        self._hold(boundary, records, 0)

    def __getitem__(self, boundary: int) -> list[ExactCarryRecord]:
        if boundary not in self.stored:
            return self.parent[boundary]
        if boundary not in self.padded:
            stored = self.stored[boundary]
            following = self[boundary + 1] if stored[0].same is not None else [None] * len(stored)
            self._hold(boundary, [_padded_record(record, nxt) for record, nxt in zip(stored, following)], 1)
        return self.padded[boundary]

    def pop(self, boundary: int) -> list[ExactCarryRecord]:
        records = self[boundary]
        previous = self.stored.get(boundary - 1)
        if previous is not None and previous[0].same is not None:  # rebuilt from this one
            self.stored[boundary - 1] = self[boundary - 1]
        del self.stored[boundary], self.padded[boundary]
        return records

    def release(self, boundary: int) -> None:
        """Let a boundary's records go; its counts stay (ever_carried)."""
        self.stored.pop(boundary, None)
        self.padded.pop(boundary, None)

    def ever_carried(self, last: int) -> torch.Tensor:
        """[layers, batch, kv_heads]: the tokens that crossed at least one of
        boundaries 1 .. last, those of the last carry plus every one a
        boundary dropped."""
        counts = [(self.counts if b in self.counts else self.parent.counts)[b] for b in range(1, last + 1)]
        return (counts[-1][0] + torch.stack([dropped for _valid, dropped in counts]).sum(dim=0)).float()


@_profiled("exact_carry")
def exact_carry_rebuild(record: ExactCarryRecord, produced: tuple, room: int = 0) -> tuple:
    """(keys, values, key_bias) of the carry that entered the boundary's
    finishing chunk, from those of the carry the boundary produced and the
    tokens it dropped. The keys and the values come flat (the valid slots
    packed, every head its own count, then ``room`` zero rows per head for
    the chunk's: exact_carry_leaves), from a produced carry stored flat."""
    entering = record.dropped.size(2)
    kept = record.keep[:, :, :entering]
    rank = (record.keep.long().cumsum(dim=2)[:, :, :entering] - 1).clamp(min=0)
    valid = kept | record.dropped
    rows = packed_rows(valid)
    survivors, new, dropped_count = record.counts
    # the entering carry's valid slots: those the boundary kept and those it dropped
    kept_slots, dropped_slots = mask_slots(kept, survivors - new), mask_slots(record.dropped, dropped_count)
    total = survivors - new + dropped_count + valid[..., 0].numel() * room
    rebuilt = []
    for tensor, dropped in zip(produced[:2], (record.dropped_keys, record.dropped_values)):
        out = tensor.new_zeros((total, tensor.size(-1)))
        if record.validity.size(2):
            out[rows[kept_slots]] = tensor[packed_rows(record.validity).gather(2, rank)[kept_slots]]
        out[rows[dropped_slots]] = dropped
        rebuilt.append(out)
    key_bias = produced[2]
    if key_bias is not None:
        if key_bias.size(2):
            key_bias = torch.where(kept, torch.gather(key_bias, 2, rank), torch.zeros_like(rank, dtype=key_bias.dtype))
        else:
            key_bias = key_bias.new_zeros(kept.shape)
        key_bias.masked_scatter_(record.dropped, record.dropped_key_bias)
    return (*rebuilt, key_bias)


@_profiled("exact_carry")
def exact_carry_leaves(
    records: list[ExactCarryRecord], produced: list[tuple], accumulators: list[ExactCarryGrads] | None = None,
    following: tuple[list[ExactCarryRecord], list[ExactCarryGrads]] | None = None,
    kv_routes: list[list[tuple]] | None = None,
) -> tuple[list[CarriedLayerState], list[ExactCarryGrads]]:
    """The carry entering a chunk (records: the boundary that produced it;
    produced: its (keys, values, key_bias)), every stored value an input
    whose gradient is added to a zero fp32 accumulator (or to the given
    ``accumulators``: a carry several rows read). ``following`` (the next
    boundary's records, the next carry's accumulators): layer by layer, the
    accumulators take the next carry's at the slots it kept
    (exact_carry_transfer) and the next carry's key and value accumulators
    are then cut to the slots it took from the chunk (exact_carry_compact),
    so the two carries' full key and value accumulators coexist for one
    layer at most. ``kv_routes`` (a shared-prompt row's carry): per layer the
    (keys, values, rows, count) of the packed accumulators the keys' and
    values' gradients go to (rows: each slot's row in them, -1 for a slot
    routed elsewhere; count: the slots routed there), in place of
    accumulators of the carry's own. Each
    layer's carry comes as a function of the chunk's keys and values that
    builds it: the layer calls it as it runs, so the leaves' backward nodes
    are the layer's first and run as soon as the layer's backward has,
    before the layers below (built ahead of the forward they would run last,
    every layer's key and value gradients waiting for them). The produced
    keys and values are stored flat, the valid slots packed (every head its
    own count) with room behind them (exact_carry_rebuild): the room takes
    the chunk's, and the attention reads the two as one tensor
    (CarriedLayerState.with_chunk) instead of a concatenated copy padded to
    the largest head. A produced tuple with a fourth entry holds stores in
    place of the carry's own keys and values: (keys, values, key_bias, rows),
    valid slot i (packed order) at row rows[i] of the stores, whose last
    rows are free for the chunk's; nothing of the carry is copied
    (CarriedLayerState.stored)."""
    anchor = torch.zeros((), device=records[0].validity.device, requires_grad=True)
    states, grads = [], []
    for layer, (record, (keys, values, key_bias, *held)) in enumerate(zip(records, produced)):
        packed = record.counts[0] if kv_routes is None else 0
        grad = accumulators[layer] if accumulators is not None else ExactCarryGrads(
            keys=None if kv_routes is not None else keys.new_zeros((packed, keys.size(-1)), dtype=torch.float32),
            values=None if kv_routes is not None else values.new_zeros((packed, values.size(-1)), dtype=torch.float32),
            key_bias=None if key_bias is None else torch.zeros_like(key_bias, dtype=torch.float32),
            log_retention=torch.zeros_like(record.log_retention),
            log_retention_prev=torch.zeros_like(record.log_retention_prev),
            rows=None if kv_routes is not None else packed_rows(record.validity),
        )
        if following is not None:
            next_records, next_grads = following
            exact_carry_transfer([grad], [next_records[layer]], [next_grads[layer]])
            exact_carry_compact(next_records[layer], next_grads[layer])
        routes = kv_routes[layer] if kv_routes is not None else [(grad.keys, grad.values, grad.rows, record.counts[0])]
        states.append(functools.partial(_exact_carry_state, record, keys, values, key_bias, grad, routes, anchor,
                                        held[0] if held else None))
        grads.append(grad)
    return states, grads


def _exact_carry_state(record, keys, values, key_bias, grad, routes, anchor, held, k_chunk, v_chunk) -> CarriedLayerState:
    """One layer's carry of exact_carry_leaves, built when its layer runs
    (``held``: the stores' row of each valid slot, or None)."""
    validity, rows, room = record.validity, packed_rows(record.validity), k_chunk[..., 0].numel()
    for stored, chunk in ((keys, k_chunk), (values, v_chunk)):
        assert stored.ndim == 2 and stored.dtype == chunk.dtype, (stored.size(), stored.dtype, chunk.dtype)
        if held is None:
            torch._assert_async(validity.sum() + room == stored.size(0), "a flat carry's rows")
        stored[stored.size(0) - room :] = chunk.detach().reshape(room, -1)
    picked = [mask_slots(to >= 0, count) for _k, _v, to, count in routes]
    routes = [(k, v, to[slots], rows[slots]) for (k, v, to, _count), slots in zip(routes, picked)]
    stores = None
    if held is not None:
        torch._assert_async(
            (validity.sum() == held.numel()) & (held < keys.size(0) - room).all(), "a stored carry's rows")
        first = keys.size(0) - room
        stores = (keys, values, torch.cat([held, torch.arange(first, first + room, device=held.device)]))
        # the leaves take the gradients; their values are the stores' rows
        keys = values = keys.new_zeros(()).expand(held.numel() + room, keys.size(1))
    keys = _AccumulatingCarry.apply(keys, [(k, to, source) for k, _v, to, source in routes], anchor)
    values = _AccumulatingCarry.apply(values, [(v, to, source) for _k, v, to, source in routes], anchor)
    placeholder = kv_placeholder(validity, keys)
    return CarriedLayerState(
        keys=placeholder,
        values=placeholder,
        with_chunk=(keys, values),
        stored=stores,
        validity=record.validity,
        orig_pos=record.orig_pos.long(),
        log_retention=_AccumulatingCarry.apply(record.log_retention, grad.log_retention, anchor),
        log_retention_prev=_AccumulatingCarry.apply(record.log_retention_prev, grad.log_retention_prev, anchor),
        grad_carry=True,
        key_bias=None if key_bias is None else _AccumulatingCarry.apply(key_bias, grad.key_bias, anchor),
        eval_log_retention=record.eval_log_retention,
        eval_log_retention_prev=record.eval_log_retention_prev,
    )


def kept_source_slots(keep: torch.Tensor, capacity: int) -> torch.Tensor:
    """[batch, kv_heads, capacity]: the candidate slot each packed carry slot
    took (pack_carry_candidates' stable order); 0 on padding slots."""
    batch, kv_heads, slots = keep.size()
    rank = keep.long().cumsum(dim=2) - 1
    index = torch.where(keep, rank.clamp(min=0, max=capacity), torch.full_like(rank, capacity))
    source = torch.zeros(batch, kv_heads, capacity + 1, dtype=torch.long, device=keep.device)
    source.scatter_(2, index, torch.arange(slots, device=keep.device).expand(batch, kv_heads, slots))
    return source[:, :, :capacity]


def _expand_index(index: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return index.view(*index.shape, *([1] * (like.ndim - 3))).expand(*index.shape, *like.shape[3:])


class _InjectAtSlots(torch.autograd.Function):
    """Zero-valued; its backward hands ``tensor`` the gradient ``grad`` at
    the slots ``index`` (dim 2) where ``mask``. It saves no copy of
    ``tensor``: only the indices, the mask and the accumulator."""

    @staticmethod
    def forward(ctx, tensor, index, mask, grad):
        ctx.save_for_backward(index, mask, grad)
        ctx.shape, ctx.dtype = tensor.shape, tensor.dtype
        return grad.new_zeros(())

    @staticmethod
    def backward(ctx, upstream):
        index, mask, grad = ctx.saved_tensors
        values = torch.where(mask.view(*mask.shape, *([1] * (grad.ndim - 3))), grad * upstream, 0.0)
        result = torch.zeros(ctx.shape, dtype=ctx.dtype, device=grad.device)
        # the masked slots' indices are distinct; the others add zero
        result.scatter_add_(2, _expand_index(index, grad), values.to(ctx.dtype))
        return result, None, None, None


class _InjectRows(torch.autograd.Function):
    """Zero-valued; its backward hands ``tensor`` [batch, kv_heads, n, dim]
    the rows ``values`` at its flat slots ``index`` (distinct). It saves the
    indices and the rows only."""

    @staticmethod
    def forward(ctx, tensor, index, values):
        ctx.save_for_backward(index, values)
        ctx.shape, ctx.dtype = tensor.shape, tensor.dtype
        return values.new_zeros(())

    @staticmethod
    def backward(ctx, upstream):
        index, values = ctx.saved_tensors
        result = torch.zeros(ctx.shape, dtype=ctx.dtype, device=values.device)
        result.view(-1, ctx.shape[-1]).index_add_(0, index, (values * upstream).to(ctx.dtype))
        return result, None, None


def exact_carry_with_room(state: CarriedLayerState, room: int) -> tuple:
    """(keys, values, key_bias) of a sweep's carry, its flat keys and values
    with ``room`` zero rows per head behind them (exact_carry_leaves)."""
    rows = state.validity[..., 0].numel() * room
    return (*(torch.cat([tensor, tensor.new_zeros((rows, tensor.size(1)))]) for tensor in state.packed_kv), state.key_bias)


def exact_carry_stored(keys: torch.Tensor, values: torch.Tensor, key_bias: torch.Tensor | None,
                       record: ExactCarryRecord, rows: torch.Tensor) -> tuple:
    """exact_carry_leaves' (keys, values, key_bias, rows) of a carry (record:
    the boundary that produced it) whose slot [b, h, s] is row rows[b, h, s]
    of the stores ``keys`` and ``values`` ([n, head_dim], their last rows
    free for a chunk's) and of ``key_bias`` ([rows below the free ones] or
    None): the key-side keep logits per slot (zeros on padding), the keys
    and values left where they are."""
    validity = record.validity
    held = rows[mask_slots(validity, record.counts[0])]
    if key_bias is not None:
        key_bias = key_bias.new_zeros(validity.shape).masked_scatter_(validity, key_bias[held])
    return keys, values, key_bias, held


@_profiled("exact_carry")
def exact_carry_transfer(
    grads: list[ExactCarryGrads], records: list[ExactCarryRecord], next_grads: list[ExactCarryGrads]
) -> None:
    """Add to a carry's key and value accumulators those of the slots the
    next carry kept from it (records: the boundary between them)."""
    for grad, record, following in zip(grads, records, next_grads):
        assert following.new_slots is None, "a compacted carry's accumulators were already transferred"
        entering = grad.rows.size(2)
        if entering == 0:
            continue
        source = kept_source_slots(record.keep, record.validity.size(2))
        survivors, new, _dropped = record.counts
        kept = mask_slots(record.validity & (source < entering), survivors - new)
        rows = grad.rows.gather(2, source.clamp(max=entering - 1))[kept]
        grad.keys.index_add_(0, rows, following.keys[following.rows[kept]])
        grad.values.index_add_(0, rows, following.values[following.rows[kept]])


def exact_carry_compact(record: ExactCarryRecord, grad: ExactCarryGrads) -> None:
    """In place: a carry's key and value accumulators cut to the slots its
    boundary (record) took from the finishing chunk, the only rows the
    injection reads once exact_carry_transfer has moved the others."""
    if grad.new_slots is not None:
        return
    source = kept_source_slots(record.keep, record.validity.size(2))
    grad.new_slots = record.validity & (source >= record.dropped.size(2))
    rows = grad.rows[mask_slots(grad.new_slots, record.counts[1])]
    grad.keys, grad.values, grad.rows = grad.keys[rows], grad.values[rows], None


@_profiled("exact_carry")
def exact_carry_injection(
    candidates: list[CarryCandidates], own_kv: list[tuple], records: list[ExactCarryRecord],
    grads: list[ExactCarryGrads],
) -> tuple[torch.Tensor, torch.Tensor]:
    """(zero-valued term, keep mismatches): the next carry's accumulated
    gradients enter the chunk's graph (records: the boundary that produced
    it; grads: its accumulators); the retention pair and key-side keep logit
    at every slot through the candidates, the keys and values of the slots
    taken from the chunk through its own. The mismatches count slots whose
    keep decision differs from the sweep's (0 when the reverse pass
    reproduces it)."""
    total = mismatches = None
    for candidate, (own_keys, own_values), record, grad in zip(candidates, own_kv, records, grads):
        source = kept_source_slots(record.keep, record.validity.size(2))
        valid = record.validity
        new = mask_slots(valid & (source >= candidate.previous_capacity), record.counts[1])
        batch, head, _slot = new
        index = (batch * own_keys.size(1) + head) * own_keys.size(2) + (source - candidate.previous_capacity)[new]
        # the new slots' rows: all of a compacted accumulator's, else picked by row
        keys, values = (grad.keys, grad.values) if grad.new_slots is not None else (
            grad.keys[grad.rows[new]], grad.values[grad.rows[new]])
        terms = [
            _InjectAtSlots.apply(candidate.log_retention, source, valid, grad.log_retention),
            _InjectAtSlots.apply(candidate.log_retention_prev, source, valid, grad.log_retention_prev),
            _InjectRows.apply(own_keys, index, keys),
            _InjectRows.apply(own_values, index, values),
        ]
        if grad.key_bias is not None:
            terms.append(_InjectAtSlots.apply(candidate.key_bias, source, valid, grad.key_bias))
        term = torch.stack(terms).sum()
        mismatch = (candidate.keep != record.keep).sum()
        total = term if total is None else total + term
        mismatches = mismatch if mismatches is None else mismatches + mismatch
    return total, mismatches


# =============================================================================
# M5 layer aggregation and the single boundary synchronization
# =============================================================================


@dataclass
class ChunkedLayerResult:
    """One decoder layer's chunk outputs consumed after the layer stack.

    The count tensors retain the graph used by the memory-reads loss.  Carry
    candidates are detached by their producers (except the reverse pass's), so
    holding them until all layers finish does not retain attention graphs.
    """

    counts: ChunkMemoryReadCounts
    candidates: CarryCandidates | None
    # memory-reads hinge: the evaluation rule's counts (no graph)
    eval_counts: ChunkMemoryReadCounts | None = None
    # reverse recompute: the chunk's own (keys, values), with their graph
    own_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    # the layer's compacted carry, where its boundary was closed as the layer
    # ended (sweep_layer_boundary)
    carried: CarriedLayerState | None = None


def sweep_layer_boundary(
    result: ChunkedLayerResult, next_chunk_len: int, bucket_size: int, dropped_kv: bool = True
) -> None:
    """One layer of an exact sweep, once it has run (in place). Nothing
    backpropagates through a sweep: the counts leave the layer's graph, so
    the caller that also cuts the hidden state frees the graph, with the
    attention's concatenated keys and values and the entering carry. Under
    per-layer capacity the layer's boundary is closed here, on its own host
    synchronisation (boundary_counts, read once: the carry's capacity and
    every count the boundary's slots are gathered by, here and in the
    reverse pass): the carry is compacted and the candidates' keys and
    values released (``dropped_kv``: but for the dropped entering tokens',
    which exact_carry_record keeps), so the sweep holds one carry per layer
    instead of the entering carry, the candidates and the next carry of
    every layer until the last has run. A sweep's carry holds its keys and
    values flat, every head its own count (CarriedLayerState.packed_kv),
    here or where finalize_chunked_layer_results compacts it."""
    counts = result.counts
    for field in fields(counts):
        value = getattr(counts, field.name)
        if isinstance(value, torch.Tensor):
            setattr(counts, field.name, value.detach())
    candidates = result.candidates
    if candidates is None or not _PER_LAYER_CAPACITY.get():
        return
    most, *counts = boundary_counts(candidates).tolist()
    candidates.counts = tuple(counts)
    capacity = bucket_carried_capacity(
        required_survivors=most,
        next_chunk_len=next_chunk_len,
        bucket_size=bucket_size,
    )
    result.carried = compact_carried_state(candidates, capacity, flat=True)
    dropped = candidates.dropped[:, :, : candidates.previous_capacity]
    candidates.dropped_kv = candidates.kv_at(dropped, candidates.counts[2]) if dropped_kv else (None, None)
    candidates.keys = candidates.values = kv_placeholder(candidates.validity, candidates.keys)
    candidates.flat_kv = None


_PER_LAYER_CAPACITY = contextvars.ContextVar(
    "chunked_per_layer_capacity", default=False
)


@contextlib.contextmanager
def per_layer_carried_capacity():
    """Inside this context finalize_chunked_layer_results buckets every
    layer's carry on its own survivor count (ChunkedTrainingConfig.
    per_layer_capacity). The model forward owns the finalize call, so the
    trainer selects the option around the model call."""
    token = _PER_LAYER_CAPACITY.set(True)
    try:
        yield
    finally:
        _PER_LAYER_CAPACITY.reset(token)


@dataclass
class ChunkedBoundaryResult:
    """Aggregated model-side outputs for one chunk."""

    carried_states: list[CarriedLayerState] | None
    memory_reads_loss: torch.Tensor
    dense_interactions: torch.Tensor
    active_interactions: torch.Tensor
    interaction_normalizer: int
    boundary_closed_frac: torch.Tensor | None
    boundary_selected: torch.Tensor | None
    boundary_valid: torch.Tensor | None
    # [batch]: each row's share of its memory-reads loss in this chunk, the
    # mean over layers (noisy, in the graph) and the evaluation rule's (no
    # graph; memory-reads hinge only)
    row_memory_reads_loss: torch.Tensor | None = None
    eval_row_memory_reads_loss: torch.Tensor | None = None
    # mw reverse recompute: every layer's carry candidates (the sweep's
    # detached, the reverse pass's with their graph)
    candidates: list[CarryCandidates] | None = None


@_profiled("finalize_boundary")
def finalize_chunked_layer_results(
    layer_results: list[ChunkedLayerResult],
    full_dense_interactions: torch.Tensor,
    next_chunk_len: int,
    bucket_size: int,
    append_only: bool = False,
    exact_pass: str | None = None,
    row_reads: bool = False,
) -> ChunkedBoundaryResult:
    """Reduce layer counts and, at non-final boundaries, compact all layers.
    ``append_only`` (force_dense): skip the packing copy wherever every
    candidate slot is kept (compact_carried_state). ``exact_pass``
    (ChunkedModelInput): "sweep" also returns the candidates, and its carry
    holds its keys and values flat (CarriedLayerState.packed_kv); "reverse" and
    "graph" return them in place of a compacted carry and boundary statistics.
    ``row_reads``: each row's noisy reads share without the evaluation
    rule's twin (the memory-reads hinge under reverse recompute).

    Exactly one device-to-host transfer selects the survivor bucket.  No layer
    performs ``.item()`` independently.  The final chunk supplies no candidates and
    therefore performs no synchronization or carry update, avoiding the
    globally-invalid tail decisions documented by
    :func:`compute_inchunk_log_retention`.
    """
    assert layer_results, "layer_results is empty"
    assert full_dense_interactions.ndim == 1
    assert next_chunk_len > 0, next_chunk_len
    assert bucket_size > 0, bucket_size

    layer_losses = [
        result.counts.memory_reads_loss(full_dense_interactions).mean()
        for result in layer_results
    ]
    memory_reads_loss = torch.stack(layer_losses).mean()
    row_memory_reads_loss = eval_row_memory_reads_loss = None
    if layer_results[0].eval_counts is not None or row_reads:
        row_memory_reads_loss = torch.stack(
            [result.counts.memory_reads_loss(full_dense_interactions) for result in layer_results]
        ).mean(dim=0)
    if layer_results[0].eval_counts is not None:
        eval_row_memory_reads_loss = torch.stack(
            [result.eval_counts.memory_reads_loss(full_dense_interactions) for result in layer_results]
        ).mean(dim=0)
    dense_active = [result.counts.summed_interactions() for result in layer_results]
    dense_interactions = torch.stack([item[0] for item in dense_active]).sum()
    active_interactions = torch.stack([item[1] for item in dense_active]).sum()
    batch, kv_heads = layer_results[0].counts.post_window_reads.size()
    interaction_normalizer = len(layer_results) * batch * kv_heads

    candidates = [result.candidates for result in layer_results]
    if all(candidate is None for candidate in candidates):
        return ChunkedBoundaryResult(
            carried_states=None,
            memory_reads_loss=memory_reads_loss,
            dense_interactions=dense_interactions,
            active_interactions=active_interactions,
            interaction_normalizer=interaction_normalizer,
            boundary_closed_frac=None,
            boundary_selected=None,
            boundary_valid=None,
            row_memory_reads_loss=row_memory_reads_loss,
            eval_row_memory_reads_loss=eval_row_memory_reads_loss,
        )
    assert all(candidate is not None for candidate in candidates), (
        "a chunk boundary must produce carry candidates for every layer"
    )
    typed_candidates = [candidate for candidate in candidates if candidate is not None]
    if exact_pass in ("reverse", "graph"):
        return ChunkedBoundaryResult(
            carried_states=None,
            memory_reads_loss=memory_reads_loss,
            dense_interactions=dense_interactions,
            active_interactions=active_interactions,
            interaction_normalizer=interaction_normalizer,
            boundary_closed_frac=None,
            boundary_selected=None,
            boundary_valid=None,
            row_memory_reads_loss=row_memory_reads_loss,
            eval_row_memory_reads_loss=eval_row_memory_reads_loss,
            candidates=typed_candidates,
        )

    if layer_results[0].carried is not None:
        # every layer closed its boundary as it ended (sweep_layer_boundary)
        carried_states = [result.carried for result in layer_results]
    else:
        survivor_required = torch.stack(
            [required_packed_capacity(candidate.keep) for candidate in typed_candidates]
        )
        sync_values = [survivor_required.amax()]
        per_layer = _PER_LAYER_CAPACITY.get()
        flat = exact_pass == "sweep"
        layer_offset = len(sync_values)
        if per_layer:
            sync_values.extend(survivor_required.unbind())
        counts_offset = len(sync_values)
        if flat:
            # a sweep's boundaries: every layer's CarryCandidates.counts in the same read
            sync_values.extend(torch.cat([boundary_counts(candidate)[1:] for candidate in typed_candidates]).unbind())
        if append_only:
            sync_values.append(
                torch.stack([candidate.keep.all() for candidate in typed_candidates]).all()
            )
        # This is the one amortized boundary synchronization across all layers.
        host_required = torch.stack(sync_values).to(device="cpu").tolist()
        append_only = append_only and bool(host_required[-1])
        if flat:
            for layer, candidate in enumerate(typed_candidates):
                candidate.counts = tuple(host_required[counts_offset + 3 * layer : counts_offset + 3 * layer + 3])
        if per_layer:
            carried_states = [
                compact_carried_state(
                    candidate,
                    bucket_carried_capacity(
                        required_survivors=int(required),
                        next_chunk_len=next_chunk_len,
                        bucket_size=bucket_size,
                    ),
                    append_only,
                    flat,
                )
                for candidate, required in zip(
                    typed_candidates, host_required[layer_offset:]
                )
            ]
        else:
            survivor_capacity = bucket_carried_capacity(
                required_survivors=int(host_required[0]),
                next_chunk_len=next_chunk_len,
                bucket_size=bucket_size,
            )
            carried_states = [
                compact_carried_state(candidate, survivor_capacity, append_only, flat)
                for candidate in typed_candidates
            ]

    selected = torch.stack(
        [candidate.keep.sum().float() for candidate in typed_candidates]
    ).sum()
    valid = torch.stack(
        [candidate.validity.sum().float() for candidate in typed_candidates]
    ).sum()
    boundary_closed_frac = 1.0 - selected / torch.clamp(valid, min=1.0)

    return ChunkedBoundaryResult(
        carried_states=carried_states,
        memory_reads_loss=memory_reads_loss,
        dense_interactions=dense_interactions,
        active_interactions=active_interactions,
        interaction_normalizer=interaction_normalizer,
        boundary_closed_frac=boundary_closed_frac,
        boundary_selected=selected,
        boundary_valid=valid,
        row_memory_reads_loss=row_memory_reads_loss,
        eval_row_memory_reads_loss=eval_row_memory_reads_loss,
        candidates=typed_candidates if exact_pass == "sweep" else None,
    )
