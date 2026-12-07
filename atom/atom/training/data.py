# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Data pipeline for eviction training: dataset loading, tokenization, blending, and concatenation.

To add a new dataset:
1. Define a filter_fn and extract_fn for your dataset
2. Create a DatasetInfo instance at the bottom of this file
3. Reference it by name in your YAML config's data.blend field
   (e.g. "MyNewDataset:0.5,OpenR1Math220k:0.5")
"""

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from atom.logging import get_logger

logger = get_logger("Data")

# Cache directory structure constants
_CACHE_DIR_NAME = "datasets_cache"
_CACHE_PLAIN = "plain"
_CACHE_TOKENIZED = "tokenized"
_CACHE_SHUFFLED = "shuffled"
_CACHE_CONCATENATED = "concatenated"

# Default parallelism for dataset operations
_DEFAULT_FILTER_NUM_PROC = 8
_DEFAULT_TOKENIZE_NUM_PROC = 32
# packed windows per arrow record batch while the concatenate stage streams
# to disk (~1.3 MB of arrow per 64k window; bounds the python-list buffer)
_CONCAT_WRITER_BATCH_SIZE = 100


# =============================================================================
# Dataset pipeline utilities
# =============================================================================


def _get_module_dir() -> Path:
    """Return the directory containing this module."""
    return Path(__file__).parent


def _load_or_create_cached_dataset(
    cache_path: Path,
    create_fn: Callable[[], Dataset],
    description: str,
    caching_enabled: bool,
    scratch_dir: Path | None = None,
) -> Dataset:
    """Load dataset from cache if available, otherwise create and optionally cache it.

    Args:
        cache_path: Path to the cached dataset.
        create_fn: Function that creates the dataset if not cached.
        description: Human-readable description for logging.
        caching_enabled: Whether to use/save cache.
        scratch_dir: Build directory create_fn may stream into (its result
            stays memory-mapped there); removed once the cache is written.

    Returns:
        The loaded or newly created dataset.
    """
    if caching_enabled and cache_path.exists():
        if (cache_path / "state.json").exists():
            logger.info(f"Loading {description} from cache: {cache_path}")
            return load_from_disk(str(cache_path))
        # save_to_disk writes the state file last: shards without it are a
        # build killed mid-save (OOM, disk quota), which load_from_disk
        # would reject -- rebuild in place instead of dying on the leftover
        logger.warning(f"Incomplete cache for {description} at {cache_path}: rebuilding")
        shutil.rmtree(cache_path)

    logger.info(f"Processing {description}")
    dataset = create_fn()

    if caching_enabled:
        logger.info(f"Saving {description} to cache: {cache_path}")
        dataset.save_to_disk(str(cache_path))
        # return the on-disk, memory-mapped dataset rather than the in-memory
        # table the build produced: otherwise every freshly built blend source
        # stays fully resident while the remaining sources build and the final
        # blend materializes (five retained builds do not fit 96 GiB of host
        # memory)
        del dataset
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        return load_from_disk(str(cache_path))

    return dataset


@dataclass
class ConfiguredTokenizer:
    """A tokenizer with pre-configured kwargs for chat template and encoding.

    Attributes:
        tokenizer: The underlying HuggingFace tokenizer.
        apply_chat_template_kwargs: Additional kwargs for apply_chat_template.
        encode_kwargs: Additional kwargs for encode.
        assistant_span_end_marker: Rendered end-of-turn marker that closes an
            assistant turn (e.g. qwen3 "<|im_end|>"); an
            assistant span covers the turn's rendered content through this
            marker. Setting it enables assistant-span mask computation during
            tokenization. Derive it with derive_assistant_span_format()
            rather than hardcoding a family's marker. May be "" for templates
            that close turns with whitespace only.
    """

    tokenizer: PreTrainedTokenizerBase
    apply_chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    encode_kwargs: dict[str, Any] = field(default_factory=dict)
    assistant_span_end_marker: str | None = None

    @property
    def assistant_mask_enabled(self) -> bool:
        """Whether tokenization also computes the assistant-span token mask."""
        return self.assistant_span_end_marker is not None

    def apply_chat_template(self, conversation: list[dict[str, str]]) -> str:
        """Apply chat template to a conversation without tokenizing."""
        return self.tokenizer.apply_chat_template(
            conversation, tokenize=False, **self.apply_chat_template_kwargs
        )

    def encode(self, prompt: str) -> list[int]:
        """Encode a prompt string to token IDs."""
        return self.tokenizer.encode(prompt, **self.encode_kwargs)

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back to a string."""
        return self.tokenizer.decode(token_ids)

    def get_hash(self) -> str:
        """Generate a unique hash based on tokenizer configuration."""
        config = {
            "tokenizer": self.tokenizer.name_or_path,
            "apply_chat_template_kwargs": self.apply_chat_template_kwargs,
            "encode_kwargs": self.encode_kwargs,
        }
        if self.assistant_mask_enabled:
            # only when enabled, so every pre-existing cache hash is unchanged
            config["assistant_span"] = {
                "end_marker": self.assistant_span_end_marker,
            }
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def _assistant_char_ranges(
        self, conversation: list[dict[str, str]], prompt: str
    ) -> list[tuple[int, int]]:
        """Char ranges of assistant-produced text in the rendered prompt: each
        assistant turn's RENDERED content through the end-of-turn marker.

        Located by replace-and-diff: the conversation is re-rendered with the
        turn's content swapped for a sentinel, and the differing region of the
        two renders is that turn's rendered content. This never searches for
        strings inside content (immune to markers appearing in document
        payloads) and also handles templates that rewrite turns during
        rendering — qwen3-style think-stripping supervises exactly the
        stripped content that is actually in the token stream. Templates that
        escape or reorder content fail the containment assert loudly.
        """
        marker = self.assistant_span_end_marker
        assert marker is not None
        assert prompt == self.apply_chat_template(conversation), (
            "prompt is not the render of this conversation"
        )
        ranges: list[tuple[int, int]] = []
        previous_end = 0
        for i, turn in enumerate(conversation):
            if turn["role"] != "assistant":
                continue
            content = turn["content"]
            assert _SPAN_PROBE_SENTINEL not in content and _SPAN_PROBE_SENTINEL not in prompt, (
                "sentinel collision; cannot locate spans"
            )
            modified = [
                dict(t) if j != i else {**t, "content": _SPAN_PROBE_SENTINEL}
                for j, t in enumerate(conversation)
            ]
            alt = self.apply_chat_template(modified)
            assert alt.count(_SPAN_PROBE_SENTINEL) == 1, (
                f"template did not embed the sentinel exactly once for turn {i}"
            )
            # cap the diff at the sentinel's own boundaries: content sharing
            # leading/trailing characters with the sentinel would otherwise
            # extend the common prefix/suffix INTO the content (silently
            # shaving span-start tokens, or tripping the marker assert on
            # legitimate data)
            sentinel_at = alt.index(_SPAN_PROBE_SENTINEL)
            start = min(_common_prefix_len(prompt, alt), sentinel_at)
            suffix_cap = min(
                len(prompt) - start,
                len(alt) - (sentinel_at + len(_SPAN_PROBE_SENTINEL)),
            )
            suffix = _common_suffix_len(prompt, alt, max_len=suffix_cap)
            end = len(prompt) - suffix
            assert start <= end, f"degenerate diff region for assistant turn {i}"
            region = prompt[start:end]
            # exact for verbatim templates; a substring when the template
            # rewrites the turn (e.g. strips think blocks); anything else
            # (escaping, reordering) is a template this locator cannot serve
            assert region == content or region in content, (
                f"assistant turn {i}: rendered region is not the turn's "
                f"content or a contiguous part of it: {region[:60]!r}"
            )
            assert prompt[end : end + len(marker)] == marker, (
                f"assistant turn {i} rendered content is not followed by {marker!r}"
            )
            reasoning = turn.get("reasoning_content") or turn.get("reasoning")
            if reasoning and reasoning in prompt[previous_end:start]:
                # the template rendered the turn's thought block ahead of its
                # content (such as qwen3's think block): supervise it
                # too. The block starts where the generation prompt for the
                # preceding turns ends; templates whose generation prompt is
                # not a prefix of the stored turn fall back to the thought
                # text itself (the opening scaffold stays unsupervised).
                header = self.tokenizer.apply_chat_template(
                    conversation[:i],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self.apply_chat_template_kwargs,
                )
                if prompt.startswith(header) and previous_end <= len(header) <= start:
                    start = len(header)
                else:
                    start = previous_end + prompt[previous_end:start].rindex(reasoning)
            assert start >= previous_end, (
                f"assistant turn {i} span overlaps the previous span"
            )
            end += len(marker)
            ranges.append((start, end))
            previous_end = end
        return ranges

    def compute_assistant_mask(
        self,
        conversation: list[dict[str, str]],
        prompt: str,
        encoded_prompt: list[int],
    ) -> list[int]:
        """Token-level 0/1 mask over encoded_prompt: 1 on tokens lying fully
        inside an assistant span (content through the end-of-turn marker).

        Char-to-token alignment uses the fast tokenizer's offset mapping on
        the very string encode() tokenized (asserted identical ids). A token
        straddling a span boundary stays 0 — never supervise a token that
        mixes scaffold and content bytes. Zero-width offsets (special tokens
        such as BOS) stay 0.
        """
        ranges = self._assistant_char_ranges(conversation, prompt)
        encoding = self.tokenizer(
            prompt, return_offsets_mapping=True, **self.encode_kwargs
        )
        assert list(encoding["input_ids"]) == list(encoded_prompt), (
            "offset-mapping tokenization diverged from encode(); mask would misalign"
        )
        mask = [0] * len(encoded_prompt)
        range_idx = 0
        for token_idx, (start, end) in enumerate(encoding["offset_mapping"]):
            if end <= start:
                continue
            while range_idx < len(ranges) and ranges[range_idx][1] <= start:
                range_idx += 1
            if (
                range_idx < len(ranges)
                and ranges[range_idx][0] <= start
                and end <= ranges[range_idx][1]
            ):
                mask[token_idx] = 1
        return mask


def configure_assistant_masking(
    data_cfg: dict[str, Any],
    configured_tokenizer: ConfiguredTokenizer,
    hf_trainer_cfg: dict[str, Any],
    chunked_training_config=None,
) -> None:
    """Wire assistant-only distillation from the YAML data block.

    data.assistant_only_distill: true enables the mask; the span end marker
    is derived from the tokenizer's own chat template (model-agnostic),
    overridable via
    data.assistant_span_end_marker for templates the probe cannot handle.
    Shared by every model family's train entry point.
    """
    if not data_cfg.get("assistant_only_distill", False):
        return
    # the shared-prompt group step (chunked_training.shared_prompt_groups) takes a
    # micro-batch of that many rows but runs every row through the model alone,
    # so the per-row normalisation below still holds there
    group = int(getattr(chunked_training_config, "shared_prompt_groups", 0) or 0)
    per_device = hf_trainer_cfg.get("per_device_train_batch_size")
    assert per_device == 1 or (group > 0 and per_device == group), (
        "assistant_only_distill requires per_device_train_batch_size == 1: "
        "per-sequence normalization of the masked KL is emergent from the "
        "per-micro-batch mask-sum denominator and silently breaks at batch > 1 "
        "(a shared-prompt group micro-batch, chunked_training.shared_prompt_groups, is the exception)"
    )
    end_marker = data_cfg.get("assistant_span_end_marker")
    if end_marker is None:
        header, end_marker = derive_assistant_span_format(
            configured_tokenizer.tokenizer,
            configured_tokenizer.apply_chat_template_kwargs,
        )
        logger.info(f"Derived assistant turn header (informational): {header!r}")
    configured_tokenizer.assistant_span_end_marker = end_marker
    logger.info(f"Assistant-only distillation ON: end marker {end_marker!r}")


def _common_prefix_len(a: str, b: str) -> int:
    """Length of the maximal common prefix of two strings."""
    return len(os.path.commonprefix((a, b)))


def _common_suffix_len(a: str, b: str, max_len: int) -> int:
    """Length of the maximal common suffix, capped so it cannot overlap the
    common prefix already accounted for."""
    return min(len(os.path.commonprefix((a[::-1], b[::-1]))), max_len)


_SPAN_PROBE_SENTINEL = "@@DMS-ASSISTANT-SPAN-PROBE-7f3a1c@@"


def derive_assistant_span_format(
    tokenizer: PreTrainedTokenizerBase,
    apply_chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Derive (assistant_turn_header, assistant_span_end_marker) from the
    tokenizer's own chat template — model-agnostic, no hardcoded markers.

    Renders a probe conversation whose assistant content is a sentinel and
    splits the assistant turn around it. The end marker is the turn trailer
    with trailing whitespace stripped ("content through the end-of-turn
    marker", exclusive of formatting newlines): qwen3 yields
    ("<|im_start|>assistant\\n<think>"
    "\\n\\n</think>\\n\\n", "<|im_end|>"). Only the marker drives span
    location (replace-and-diff needs no header); the header is returned for
    logging and sanity checks.
    """
    configured = ConfiguredTokenizer(
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs or {},
    )
    probe = [
        {"role": "user", "content": "probe"},
        {"role": "assistant", "content": _SPAN_PROBE_SENTINEL},
    ]
    prev = configured.apply_chat_template(probe[:1])
    full = configured.apply_chat_template(probe)
    assert full.startswith(prev), "chat template is not prefix-stable on the probe"
    turn_text = full[len(prev) :]
    assert turn_text.count(_SPAN_PROBE_SENTINEL) == 1, (
        "chat template did not embed the probe content verbatim exactly once"
    )
    header, trailer = turn_text.split(_SPAN_PROBE_SENTINEL)
    return header, trailer.rstrip()


def _iter_concat_token_streams(
    samples,
    concat_up_to: int,
    one_per_window: bool = False,
) -> Iterator[dict[str, Any]]:
    """Pack tokenized samples into fixed-length contexts, one window at a time;
    the tokens of a sample that overflow a context are dropped (each context
    starts with a new sample).

    Factored out so the trim/carry semantics are unit-testable. When the tokenization stage
    produced an assistant_mask, it is concatenated, trimmed, and carried in
    exact lockstep with encoded_prompt — a packing cut through an assistant
    span truncates the mask with the tokens. A generator so the build can
    stream windows to disk: every window carries its ids as python lists
    twice (trimmed + untrimmed) plus the raw text, and a ~740M-token source
    held as one list does not fit 96 GiB of host memory.

    `one_per_window` yields every sample alone (trimmed to concat_up_to, never
    concatenated): the collator pads it at the end.
    """
    if one_per_window:
        for sample in samples:
            window = {
                "prompt": sample["prompt"],
                "encoded_prompt": sample["encoded_prompt"][:concat_up_to],
                "num_samples": 1,
                "encoded_prompt_untrimmed": sample["encoded_prompt"],
            }
            if "assistant_mask" in sample:
                window["assistant_mask"] = sample["assistant_mask"][:concat_up_to]
            yield window
        return
    current_context: dict[str, Any] = {
        "prompt": "",
        "encoded_prompt": [],
        "num_samples": 0,
    }
    has_mask: bool | None = None

    for sample in samples:
        sample_has_mask = "assistant_mask" in sample
        if has_mask is None:
            has_mask = sample_has_mask
            if has_mask:
                current_context["assistant_mask"] = []
        assert sample_has_mask == has_mask, (
            "mixed masked and unmasked samples in one source"
        )
        current_context["prompt"] += sample["prompt"]
        current_context["encoded_prompt"] += sample["encoded_prompt"]
        if has_mask:
            assert len(sample["assistant_mask"]) == len(sample["encoded_prompt"]), (
                "assistant_mask out of lockstep with encoded_prompt"
            )
            current_context["assistant_mask"] += sample["assistant_mask"]
        current_context["num_samples"] += 1

        while len(current_context["encoded_prompt"]) >= concat_up_to:
            # Store the full context before trimming
            full_encoded = current_context["encoded_prompt"]
            current_context["encoded_prompt_untrimmed"] = full_encoded
            current_context["encoded_prompt"] = full_encoded[:concat_up_to]
            full_mask = None
            if has_mask:
                full_mask = current_context["assistant_mask"]
                current_context["assistant_mask"] = full_mask[:concat_up_to]
            yield current_context

            # the overflow tokens are dropped
            current_context = {
                "prompt": "",
                "encoded_prompt": [],
                "num_samples": 0,
            }
            if has_mask:
                current_context["assistant_mask"] = []


def _concat_token_streams(samples, concat_up_to: int) -> list[dict[str, Any]]:
    """The packed windows as a list (unit tests and small in-memory callers)."""
    return list(_iter_concat_token_streams(samples, concat_up_to))


@dataclass
class DatasetInfo:
    """Configuration for loading and processing a dataset.

    To add a new dataset, create a DatasetInfo instance with:
    - args/kwargs for HuggingFace load_dataset
    - filter_fn to select relevant samples
    - extract_fn to transform samples into chat format

    See the dataset definitions at the bottom of this file for examples.

    Attributes:
        args: Positional arguments for load_dataset.
        kwargs: Keyword arguments for load_dataset.
        filter_fn: Function to filter dataset samples.
        extract_fn: Function to extract/transform samples into chat format.
        caching_enabled: Whether to cache intermediate results to disk.
    """

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    filter_fn: Callable[[Any], bool]
    extract_fn: Callable[[Any], Any]
    caching_enabled: bool = True

    def get_str_identifier(self) -> str:
        """Return a JSON string uniquely identifying this dataset configuration."""
        identifier_parts = {
            "args": self.args,
            "kwargs": self.kwargs,
            "filter_fn": self.filter_fn.__name__,
            "extract_fn": self.extract_fn.__name__,
        }
        return json.dumps(identifier_parts, sort_keys=True)

    def get_hash(self) -> str:
        """Generate a unique hash based on dataset configuration."""
        return hashlib.sha256(self.get_str_identifier().encode()).hexdigest()

    def _get_cache_base_path(self) -> Path:
        """Return the base cache directory path for this dataset."""
        return _get_module_dir() / _CACHE_DIR_NAME / self.get_hash()

    def _load_plain_dataset(self) -> Dataset:
        """Load and process the raw dataset (filter + extract)."""
        cache_path = self._get_cache_base_path() / _CACHE_PLAIN

        def create_dataset() -> Dataset:
            # no_checks: a data_files subset of a hub repo builds only the
            # splits the files cover, but verify_splits still compares against
            # the repo's full metadata — emozilla/pg19 raises
            # ExpectedMoreSplitsError({'test','validation'}), and a partial
            # train (fineweb-edu single shard) would fail the size check.
            # Passed here rather than in kwargs so cache hashes are unchanged.
            dataset = load_dataset(
                *self.args, verification_mode="no_checks", **self.kwargs
            )
            # load_from_cache_file=False on every HuggingFace op in this module:
            # a changed filter_fn or extract_fn does not reliably move
            # HuggingFace's fingerprint, so a cache-*.arrow written by an earlier
            # version of the function is silently reloaded and the change never
            # takes effect. The same holds for shuffle.
            dataset = dataset.filter(
                self.filter_fn,
                num_proc=_DEFAULT_FILTER_NUM_PROC,
                load_from_cache_file=False,
            )
            dataset = dataset.map(
                self.extract_fn,
                num_proc=_DEFAULT_FILTER_NUM_PROC,
                load_from_cache_file=False,
            )
            return dataset

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_dataset,
            description=f"plain dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _tokenize_dataset(
        self,
        dataset_fn: Callable[[], Dataset],
        configured_tokenizer: ConfiguredTokenizer,
    ) -> Dataset:
        """Apply tokenization to a dataset."""
        cache_path = (
            self._get_cache_base_path() / _CACHE_TOKENIZED / configured_tokenizer.get_hash()
        )

        def create_tokenized() -> Dataset:
            def render(conversation: list[dict[str, Any]]) -> dict[str, Any]:
                prompt = configured_tokenizer.apply_chat_template(conversation)
                encoded_prompt = configured_tokenizer.encode(prompt)
                result = {"prompt": prompt, "encoded_prompt": encoded_prompt}
                if configured_tokenizer.assistant_mask_enabled:
                    result["assistant_mask"] = configured_tokenizer.compute_assistant_mask(
                        conversation, prompt, encoded_prompt
                    )
                return result

            def apply_tokenizer(sample: dict[str, Any]) -> dict[str, Any]:
                if "token_ids" in sample:
                    # a sampled row (rollout_rows_extract_fn): the sampler's
                    # own tokens, never re-rendered; the completion is the
                    # supervised span
                    ids = [int(t) for t in sample["token_ids"]]
                    start = int(sample["completion_start"])
                    assert 0 < start < len(ids), (start, len(ids))
                    result = {"prompt": "", "encoded_prompt": ids}
                    if configured_tokenizer.assistant_mask_enabled:
                        result["assistant_mask"] = [False] * start + [True] * (len(ids) - start)
                    return result
                if "conversations" in sample:
                    # a pre-packed bin: each conversation is rendered on its
                    # own (own BOS) and the streams are concatenated, exactly
                    # what the packer would do with the conversations in this
                    # order -- except that the order survives shuffling
                    parts = [render(c) for c in sample["conversations"]]
                    result = {
                        "conversations": sample["conversations"],
                        "prompt": "".join(p["prompt"] for p in parts),
                        "encoded_prompt": [t for p in parts for t in p["encoded_prompt"]],
                    }
                    if configured_tokenizer.assistant_mask_enabled:
                        result["assistant_mask"] = [
                            m for p in parts for m in p["assistant_mask"]
                        ]
                    return result
                conversation = sample["conversation"]
                return {"conversation": conversation, **render(conversation)}

            return dataset_fn().map(
                apply_tokenizer,
                num_proc=_DEFAULT_TOKENIZE_NUM_PROC,
                load_from_cache_file=False,
            )

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_tokenized,
            description=f"tokenized dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _shuffle_dataset(
        self,
        dataset_fn: Callable[[], Dataset],
        configured_tokenizer: ConfiguredTokenizer,
        shuffle_seed: int,
    ) -> Dataset:
        """Shuffle dataset with a given seed."""
        cache_path = (
            self._get_cache_base_path()
            / _CACHE_SHUFFLED
            / configured_tokenizer.get_hash()
            / f"shuffle_seed_{shuffle_seed}"
        )

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=lambda: dataset_fn().shuffle(
                seed=shuffle_seed, load_from_cache_file=False
            ),
            description=f"shuffled dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _concatenate_dataset(
        self,
        dataset_fn: Callable[[], Dataset],
        configured_tokenizer: ConfiguredTokenizer,
        shuffle_seed: int | None,
        concat_up_to: int,
        one_per_window: bool = False,
    ) -> Dataset:
        """Concatenate samples to create fixed-length contexts (the tokens that
        overflow a context are dropped).

        Args:
            dataset_fn: Producer of the tokenized (or shuffled) dataset.
            configured_tokenizer: Tokenizer used (for cache path).
            shuffle_seed: Shuffle seed used (for cache path).
            concat_up_to: Target context length in tokens.

        Returns:
            Dataset with concatenated samples.
        """
        cache_path = (
            self._get_cache_base_path()
            / _CACHE_CONCATENATED
            / configured_tokenizer.get_hash()
            / f"shuffle_seed_{shuffle_seed}"
            / f"concat_up_to_{concat_up_to}"
            # the name the packed caches already carry
            / ("one_per_window" if one_per_window else "always_start_new_True")
        )

        # The windows stream to an arrow file in writer batches instead of
        # Dataset.from_list over the whole source (python lists for every
        # window plus the full in-memory table: ~740M tokens do not fit 96 GiB
        # of host memory). Same rows, columns and
        # types as the from_list build.
        scratch_dir = (
            cache_path.parent / f".build-{cache_path.name}" if self.caching_enabled else None
        )

        def windows(samples: Dataset) -> Iterator[dict[str, Any]]:
            yield from _iter_concat_token_streams(
                tqdm(samples, desc="Concatenating dataset"), concat_up_to, one_per_window
            )

        def build(cache_dir: str, keep_in_memory: bool) -> Dataset:
            result = Dataset.from_generator(
                windows,
                gen_kwargs={"samples": dataset_fn()},
                cache_dir=cache_dir,
                keep_in_memory=keep_in_memory,
                # a fixed id: the scratch build is private to this cache path,
                # and hashing the input dataset into a fingerprint is needless
                fingerprint=hashlib.sha256(str(cache_path).encode()).hexdigest()[:16],
                writer_batch_size=_CONCAT_WRITER_BATCH_SIZE,
            )
            logger.info(f"Created concatenated dataset with {len(result)} samples")
            return result

        def create_concatenated() -> Dataset:
            if scratch_dir is None:
                with tempfile.TemporaryDirectory() as tmp:
                    return build(tmp, keep_in_memory=True)
            shutil.rmtree(scratch_dir, ignore_errors=True)
            return build(str(scratch_dir), keep_in_memory=False)

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_concatenated,
            description=f"concatenated dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
            scratch_dir=scratch_dir,
        )

    def get_dataset(
        self,
        configured_tokenizer: ConfiguredTokenizer,
        concat_up_to: int | None,
        shuffle_seed: int | None = None,
        one_per_window: bool = False,
    ) -> Dataset:
        """Load and process dataset through the full pipeline.

        The pipeline stages are:
        1. Load raw dataset and apply filter/extract functions
        2. Tokenize using the configured tokenizer
        3. Optionally shuffle with given seed
        4. Optionally concatenate samples to fixed-length contexts

        Each stage is cached independently, and stages chain lazily: a stage
        whose cache exists never materializes its inputs, so a machine holding
        only the final packed caches (e.g. a datasets_cache transferred from
        the hub or another cluster) serves them without re-downloading or
        re-processing the raw corpora.

        Args:
            configured_tokenizer: Tokenizer configuration for encoding.
            concat_up_to: Target context length in tokens. If None, no concatenation.
            shuffle_seed: Random seed for shuffling. If None, no shuffling.
            one_per_window: One sample per context, padded by the collator.

        Returns:
            Processed HuggingFace Dataset.
        """
        # Stages 1-3 as thunks: each runs only if a later stage misses its
        # cache and needs the actual rows.
        def tokenized_fn() -> Dataset:
            return self._tokenize_dataset(self._load_plain_dataset, configured_tokenizer)

        def shuffled_fn() -> Dataset:
            return self._shuffle_dataset(tokenized_fn, configured_tokenizer, shuffle_seed)

        pre_concat_fn = tokenized_fn if shuffle_seed is None else shuffled_fn

        if concat_up_to is None:
            return pre_concat_fn()

        return self._concatenate_dataset(
            pre_concat_fn,
            configured_tokenizer,
            shuffle_seed,
            concat_up_to,
            one_per_window,
        )


# =============================================================================
# Data blending
# =============================================================================


def mean_assistant_tokens(dataset: Dataset) -> float:
    """Assistant tokens per context of a packed source (its assistant_mask)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    flat = pc.list_flatten(dataset.data.column("assistant_mask"))
    return pc.sum(pc.cast(flat, pa.int64())).as_py() / max(len(dataset), 1)


@dataclass
class DataBlendElement:
    """A single dataset element with its blend weight."""

    dataset: DatasetInfo
    weight: float  # weight in the datablend (should be > 0.0)

    def __post_init__(self):
        assert self.weight > 0.0, f"weight: {self.weight} is not greater than 0.0"


class DataBlend:
    """Blends multiple datasets with configurable weights.

    Args:
        data_blend_elements: list of datasets along with their weights in the datablend
        configured_tokenizer: the tokenizer to use for the dataset
        train_samples: the number of samples to provide
        seed: used for datasets and datablend shuffling
        concat_up_to: each sample is concatenated to match this length; the
            suffixes of documents that do not fit are discarded
        one_per_window: one sample per context, never concatenated (the
            collator pads it at the end); each sample carries its source's
            index in the blend (dms_source).
        length_neutral_ce: each sample carries its source's mean assistant
            tokens (dms_ce_normalizer), the divisor of its summed CE.
        row_length_ce: with length_neutral_ce, the divisor is the sample's own
            assistant tokens instead (the per-sequence mean of GRPO).
        keep_order: the sources' rows in file order and the blend's draws
            unshuffled (the shared-prompt group step: a group's rows are
            consecutive in the file and must stay together).
    """

    def __init__(
        self,
        data_blend_elements: list[DataBlendElement],
        configured_tokenizer: ConfiguredTokenizer,
        train_samples: int,
        seed: int = 42,
        concat_up_to: int | None = None,
        one_per_window: bool = False,
        length_neutral_ce: bool = False,
        keep_order: bool = False,
        row_length_ce: bool = False,
    ):
        """Initialize the data blend with weighted datasets."""
        self.configured_tokenizer = configured_tokenizer
        logger.info(f"Configured tokenizer: {self.configured_tokenizer}")

        logger.info(f"Initializing DataBlend with {len(data_blend_elements)} data blend elements")

        self.dataset_weights = []
        self.datasets = []
        self.dataset_iterators = []

        for dbe in tqdm(data_blend_elements, desc="Processing data blend elements"):
            logger.info(f"Data blend element: {dbe.dataset.get_str_identifier()}")
            logger.info(f"Data blend element weight: {dbe.weight}")
            self.dataset_weights.append(dbe.weight)
            self.datasets.append(
                dbe.dataset.get_dataset(
                    configured_tokenizer=self.configured_tokenizer,
                    concat_up_to=concat_up_to,
                    shuffle_seed=None if keep_order else seed,
                    one_per_window=one_per_window,
                )
            )
            self.dataset_iterators.append(0)
        self.one_per_window = one_per_window
        self.ce_normalizers = None
        assert not row_length_ce or length_neutral_ce, "row_length_ce sets length_neutral_ce's divisor"
        self.row_length_ce = row_length_ce
        if length_neutral_ce:
            self.ce_normalizers = [mean_assistant_tokens(ds) for ds in self.datasets]
            logger.info(f"Length-neutral CE: mean assistant tokens per source {self.ce_normalizers}")

        self.normalized_weights = np.array(self.dataset_weights, dtype=np.float64)
        self.normalized_weights /= self.normalized_weights.sum()

        # self[id] ->  dataset id
        self.sample_mapping = []
        for i, nw in enumerate(self.normalized_weights):
            nw = nw.item()
            self.sample_mapping.append(np.full(int(nw * train_samples), i))

        self.sample_mapping = np.concatenate(self.sample_mapping, axis=0)
        if not keep_order:
            rng = np.random.default_rng(seed=seed)
            rng.shuffle(self.sample_mapping)

    def __len__(self):
        return len(self.sample_mapping)

    def __getitem__(self, index: int):
        ds_idx = self.sample_mapping[index]
        ds_sample_idx = self.dataset_iterators[ds_idx]
        ds_sample_idx %= len(self.datasets[ds_idx])

        ds_sample = self.datasets[ds_idx][ds_sample_idx]
        self.dataset_iterators[ds_idx] += 1

        input_ids = np.array(ds_sample["encoded_prompt"], dtype=np.int64)

        ds_sample_augmented = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids, dtype=bool),
            # Dataset.from_generator materializes DataBlend in this stable
            # global order.  Carry the identity through collation so eviction
            # noise can be keyed by the sample instead of rank/microstep.
            "dms_sample_id": np.int64(index),
        }
        if "assistant_mask" in ds_sample:
            distill_mask = np.array(ds_sample["assistant_mask"], dtype=bool)
            assert distill_mask.shape == input_ids.shape, (
                "assistant_mask out of lockstep with input_ids"
            )
            ds_sample_augmented["distill_mask"] = distill_mask
        if self.ce_normalizers is not None:
            if self.row_length_ce:
                ds_sample_augmented["dms_ce_normalizer"] = np.float32(np.asarray(ds_sample["assistant_mask"], dtype=bool).sum())
            else:
                ds_sample_augmented["dms_ce_normalizer"] = np.float32(self.ce_normalizers[ds_idx])
        if self.one_per_window:
            ds_sample_augmented["dms_source"] = np.int64(ds_idx)
        return ds_sample_augmented


# =============================================================================
# Dataset definitions
#
# To add a new dataset:
# 1. Define filter_fn and extract_fn functions
# 2. Create a DatasetInfo instance
# 3. Reference it by name in YAML config data.blend field
# =============================================================================


## OpenR1-Math-220k
def openr1_math_220k_filter_fn(ds_elem: Any) -> bool:
    """Keep samples with a verified correct solution and a stable source ID.

    3 of the 65106 correctness-verified rows carry a null ``uuid``. Admitting
    them shifts every concatenation boundary after them, so training contexts
    stop matching earlier runs.
    """
    uuid = ds_elem.get("uuid")
    return any(ds_elem["correctness_math_verify"]) and isinstance(uuid, str) and bool(uuid)


def openr1_math_220k_extract_fn(ds_elem: Any) -> dict[str, Any]:
    """Extract problem-solution chat format from a dataset element."""
    problem = ds_elem["problem"]
    solution = None
    for gen, correctness in zip(ds_elem["generations"], ds_elem["correctness_math_verify"]):
        if correctness:
            solution = gen

    assert solution is not None, (
        "solution is None, filtering should remove problems without correct solutions"
    )

    chat = {
        "conversation": [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": solution},
        ]
    }

    return chat


OpenR1Math220k = DatasetInfo(
    args=("open-r1/OpenR1-Math-220k",),
    kwargs={"split": "train"},
    filter_fn=openr1_math_220k_filter_fn,
    extract_fn=openr1_math_220k_extract_fn,
)


## Long-document corpora
def raw_text_keep_all_filter_fn(ds_elem: Any) -> bool:
    """Keep every document; slicing happens in the load_dataset split."""
    return True


def raw_text_user_turn_extract_fn(ds_elem: Any) -> dict[str, Any]:
    """Wrap a raw document as a single user turn.

    Matches how long-context evaluations present a document (one user
    message carrying it); there is no assistant turn to imitate — the
    distillation teacher provides the training signal on every position.
    """
    return {"conversation": [{"role": "user", "content": ds_elem["text"]}]}


## Long-context instruction QA. An instruction-tuned teacher is far off-distribution on
## raw text in a user turn, so the KL carries no keep-pressure there; these sources put the
## KL-bearing positions in answers that are grounded in genuinely long real
## documents. Char budgets keep one whole task inside a 65536 context:
## the packing drops whatever crosses the packing boundary,
## which would be the answer turn.

# ~4 chars/token for prose: 235k chars ~ 58k tokens of context, leaving
# room for question + answer + template inside 65536
_TASK_CONTEXT_CHAR_BUDGET = 235_000
_MIN_LONG_CONTEXT_CHARS = 130_000  # ~32k tokens: below this, not a long task


def _longmit_docs(ds_elem: Any) -> tuple[list[str], list[str], set[str]]:
    """Normalize LongMIT's all_docs/clue_docs (datasets yields a Sequence of
    structs as dict-of-lists per row; handle list-of-dicts too)."""
    docs, clues = ds_elem["all_docs"], ds_elem["clue_docs"]
    if isinstance(docs, dict):
        ids, contents = list(docs["id"]), list(docs["content"])
    else:
        ids = [d["id"] for d in docs]
        contents = [d["content"] for d in docs]
    clue_ids = set(clues["id"]) if isinstance(clues, dict) else {d["id"] for d in clues}
    return ids, contents, clue_ids


def _longmit_kept_prefix(ds_elem: Any) -> tuple[list[str], bool]:
    """Docs kept under the context char budget (in published order) and
    whether every clue (evidence) doc survived the cut. Rows are refilled
    with padding docs to fixed lengths up to 128k tokens, so truncation is
    routine; a row whose evidence would be cut is rejected instead of
    corrupted (filter and extract share this exact computation)."""
    ids, contents, clue_ids = _longmit_docs(ds_elem)
    kept, total, kept_ids = [], 0, set()
    for doc_id, content in zip(ids, contents):
        if total + len(content) > _TASK_CONTEXT_CHAR_BUDGET:
            break
        kept.append(content)
        kept_ids.add(doc_id)
        total += len(content)
    return kept, clue_ids <= kept_ids and total >= _MIN_LONG_CONTEXT_CHARS


def _stable_thin(key: str, modulus: int) -> bool:
    """Deterministic ~1/modulus subsample, independent of row ordering and
    process (python hash() is seed-randomized; md5 is not). Bounds the
    blend-prep concat stage, which holds a full packed source in python
    lists: unthinned LongMIT (~16.5k passing rows, ~840M tokens) does not
    fit 96 GiB of host memory."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % modulus == 0


def longmit_en_clue_fit_thinned_filter_fn(ds_elem: Any) -> bool:
    if ds_elem["language"] != "en":
        return False
    # ~16.5k passing rows on the full split / 3 ~ 5.5k = 1.8x the 3,080
    # rows the 0.35 slice consumes, ~19 GB concat peak
    if not _stable_thin(ds_elem["question"] + ds_elem["answer"], 3):
        return False
    _, ok = _longmit_kept_prefix(ds_elem)
    return ok


def longmit_qa_extract_fn(ds_elem: Any) -> dict[str, Any]:
    kept, _ = _longmit_kept_prefix(ds_elem)
    context = "\n\n".join(kept)
    return {
        "conversation": [
            {"role": "user", "content": context + "\n\n" + ds_elem["question"]},
            {"role": "assistant", "content": ds_elem["answer"]},
        ]
    }


# LongMIT-128K (arXiv 2409.01893): multi-hop QA by Qwen2-72B-Instruct over
# graph-related real docs (books/arXiv/PubMed/law/finance), contexts refilled
# with padding docs to fixed lengths. En+Zh; license Apache-2.0 (HF card).
LongMIT128K = DatasetInfo(
    args=("donmaclean/LongMIT-128K",),
    kwargs={"split": "train"},
    filter_fn=longmit_en_clue_fit_thinned_filter_fn,
    extract_fn=longmit_qa_extract_fn,
)


def extend_rows_keep_all_filter_fn(ds_elem: Any) -> bool:
    return True


# Rollout rows of the policy-gradient extend stage (scripts/rl_rollout.py):
# one iteration's sampled completions as rows, at a path the
# training config names (data.rollout_rows), bound here so the blend can
# draw them by name ("RolloutRows:1.0").
RolloutRows: DatasetInfo | None = None


def rollout_rows_extract_fn(ds_elem: Any) -> dict[str, Any]:
    """A sampled row: prompt + completion token ids and where the completion
    starts (the tokenizer stage keeps them as they are)."""
    return {"token_ids": ds_elem["token_ids"], "completion_start": ds_elem["completion_start"]}


def set_rollout_rows(path: str) -> DatasetInfo:
    global RolloutRows
    RolloutRows = DatasetInfo(
        args=("json",),
        kwargs={"split": "train", "data_files": path},
        filter_fn=extend_rows_keep_all_filter_fn,
        extract_fn=rollout_rows_extract_fn,
    )
    return RolloutRows
