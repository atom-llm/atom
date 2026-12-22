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

"""Eviction training engine: model configuration, distillation, noise, trainer state, and combined model."""

import functools
import hashlib
import json
import os
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
import dataclasses
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.attention.flex_attention import create_block_mask
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from atom.core import (
    AtomTrainingStateAux,
    compile_projections_per_shape,
    drop_removed_config_keys,
    fail_past_the_recompile_limit,
)
from atom.chunked_training import (
    CarriedLayerState,
    ChunkedModelInput,
    ChunkedTrainingConfig,
    HashNoise,
    compute_masked_dense_causal_interactions,
    ExactCarryRecords,
    dense_carry_reproduction,
    exact_carry_difference,
    exact_carry_injection,
    exact_carry_kept_new,
    exact_carry_leaves,
    exact_carry_with_room,
    kept_source_slots,
    mask_slots,
    packed_rows,
    exact_carry_reproduction,
    kv_placeholder,
    own_carry_slice,
    exact_carry_rebuild,
    exact_carry_record,
    exact_carry_stored,
    per_layer_carried_capacity,
    reverse_recompute_carry,
    reverse_recompute_carry_pair,
    reverse_recompute_injection,
    reads_law_target,
    same_graph_carry,
)
from atom.logging import get_logger
from atom.rope import rope_scaling_overrides

logger = get_logger("Engine")


# =============================================================================
# Model configuration and loading
# =============================================================================

_ATOM_PROJ_ALPHA_PATTERN = "dms_proj_alpha"
_ATOM_MULTI_WINDOW_PATTERN = "dms_multi_window"
# zeroed on fresh runs so training starts exactly dense (their product/score is 0)
_ATOM_MULTI_WINDOW_ZERO_PATTERNS = (
    "dms_multi_window_qk_scorer",
)
_UNFROZEN_DUMMY_PATTERN = "_unfrozen_dummy_param"
_EXTEND_FAMILY_ATTR = "_dms_extend_optimizer_family"


@dataclass
class ModelArguments:
    """Arguments for specifying a model to load."""

    model_name_or_path: str = field(
        default="Qwen/Qwen3-0.6B",
        metadata={
            "help": "Path to pretrained model or model identifier from huggingface.co/models."
        },
    )
    dtype: str = field(
        default="bfloat16",
        metadata={"help": "Data type for model weights (e.g., 'bfloat16', 'float16', 'float32')."},
    )
    forward_fn_kwargs: dict[str, Any] = field(
        default_factory=dict, metadata={"help": "Additional arguments for the forward function."}
    )
    rope_scaling: dict[str, Any] | None = field(
        default=None,
        metadata={
            "help": "Validated RoPE-scaling recipe merged into the loaded config."
        },
    )
    tokenizer_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": "Where the tokenizer is loaded from (default: model_name_or_path). "
            "The tokenized-dataset cache is keyed by the tokenizer's name_or_path, so "
            "students that share a tokenizer share a cache only when this names one "
            "stable source (e.g. the base model id)."
        },
    )


@dataclass
class DistillationModelArguments:
    """Arguments for the student, which is its own teacher (teacher mode)."""

    student: ModelArguments = field(default_factory=ModelArguments)


def _is_trainable_param(
    name: str, multi_window_enabled: bool, key_gate: bool = False
) -> bool:
    """Check if a parameter should have gradients enabled for eviction training.

    Multi-window training freezes the one-shot gate (dms_proj_alpha and its
    norm): eviction decisions come from the multi-window scorer, so the gate
    stays at its zeroed dense start, unless the gate is the scorer's key-side
    term (dms_multi_window_key_gate).
    """
    if multi_window_enabled and _ATOM_PROJ_ALPHA_PATTERN in name:
        return key_gate
    return (
        _ATOM_PROJ_ALPHA_PATTERN in name
        or _ATOM_MULTI_WINDOW_PATTERN in name
        or _UNFROZEN_DUMMY_PATTERN in name
    )


def _configure_gradients(model: PreTrainedModel) -> tuple[list[str], list[str]]:
    """Configure which parameters require gradients for eviction training.

    Only eviction projection alpha parameters and unfrozen dummy parameters are trainable.

    Returns:
        Tuple of (disabled_grad_names, enabled_grad_names).
    """
    disabled_grad: list[str] = []
    enabled_grad: list[str] = []

    multi_window_enabled = getattr(model.config, "dms_multi_window_enabled", False)
    key_gate = getattr(model.config, "dms_multi_window_key_gate", False)
    for name, param in model.named_parameters():
        if _is_trainable_param(name, multi_window_enabled, key_gate):
            param.requires_grad = True
            enabled_grad.append(name)
        else:
            param.requires_grad = False
            disabled_grad.append(name)

    return disabled_grad, enabled_grad


def _rope_kwargs(
    model_constructor: type[PreTrainedModel],
    model_args: ModelArguments,
) -> dict[str, Any]:
    """Build merged ``from_pretrained`` overrides for optional YaRN."""
    if not model_args.rope_scaling:
        return {}
    overrides = rope_scaling_overrides(
        model_constructor.config_class.from_pretrained(
            model_args.model_name_or_path
        ),
        model_args.rope_scaling,
    )
    logger.info(f"Applying rope scaling overrides: {overrides}")
    return overrides


def get_student_model(
    model_args: DistillationModelArguments,
    model_constructor: type[PreTrainedModel],
    zero_out_proj_alpha: bool,
    dms_kwargs: dict[str, Any] | None,
) -> PreTrainedModel:
    """Load and configure a student model for eviction distillation training.

    Args:
        model_args: Distillation model arguments containing student config.
        model_constructor: Model class with from_pretrained method.
        zero_out_proj_alpha: If True, zero out eviction projection alpha parameters.
        dms_kwargs: Additional keyword arguments for model construction.

    Returns:
        Configured student model in training mode.
    """
    # a training config of an earlier run may name removed options
    dms_kwargs = dict(dms_kwargs or {})
    drop_removed_config_keys(dms_kwargs)

    logger.info(
        f"Loading student model from {model_args.student.model_name_or_path} "
        f"with dtype {model_args.student.dtype} and dms kwargs {json.dumps(dms_kwargs, indent=4)}"
    )

    model = model_constructor.from_pretrained(
        model_args.student.model_name_or_path,
        dtype=model_args.student.dtype,
        **dms_kwargs,
        **_rope_kwargs(model_constructor, model_args.student),
    )

    if zero_out_proj_alpha:
        for name, param in model.named_parameters():
            if (
                _ATOM_PROJ_ALPHA_PATTERN in name
                and f"{_ATOM_PROJ_ALPHA_PATTERN}_norm" not in name
            ) or any(pattern in name for pattern in _ATOM_MULTI_WINDOW_ZERO_PATTERNS):
                logger.info(f"Zeroing out {name}")
                param.data.zero_()

    disabled_grad, enabled_grad = _configure_gradients(model)
    logger.info(f"Disabled gradients for: {disabled_grad}")
    logger.info(f"Enabled gradients for: {enabled_grad}")

    model.train()
    return model


def attach_extend_lora(
    model: PreTrainedModel,
    config: ChunkedTrainingConfig,
) -> torch.nn.Module:
    """Attach LoRA and enable every approved extend-stage parameter family.

    PEFT intentionally freezes every non-adapter parameter when wrapping the
    model.  The extend stage jointly adapts LoRA, input embeddings, base-model
    normalization weights, and the arm's eviction policy.  Validate every
    requested Qwen projection before and after injection because PEFT otherwise
    skips partially unmatched targets.
    """
    if not config.lora_enabled:
        return enable_full_finetune(model, config)
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise ImportError(
            "chunked extend training requires peft==0.20.0"
        ) from error

    expected_modules: dict[str, list[str]] = {}
    named_modules = dict(model.named_modules())
    embedding_parameter_ids = {
        id(parameter) for parameter in model.get_input_embeddings().parameters()
    }
    normalization_parameter_ids = {
        id(parameter)
        for module_name, module in named_modules.items()
        if "dms_" not in module_name
        and (
            isinstance(module, torch.nn.LayerNorm)
            or module.__class__.__name__.endswith("RMSNorm")
        )
        for parameter in module.parameters(recurse=False)
    }
    if not embedding_parameter_ids:
        raise RuntimeError("extend stage found no input-embedding parameters")
    if not normalization_parameter_ids:
        raise RuntimeError(
            "extend stage found no base-model normalization parameters"
        )
    for target in config.lora_target_modules:
        matches = [
            name
            for name, module in named_modules.items()
            if name.rsplit(".", 1)[-1] == target
            and isinstance(module, torch.nn.Linear)
        ]
        if not matches:
            raise ValueError(f"LoRA target {target!r} matched no Linear modules")
        expected_modules[target] = matches

    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    cuda_devices = sorted(
        {
            parameter.device.index
            for parameter in model.parameters()
            if parameter.device.type == "cuda"
            and parameter.device.index is not None
        }
    )
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(config.adapter_init_seed)
        wrapped = get_peft_model(model, lora_config)

    arm = config.effective_arm
    # the multi-window keep logit's key-side term (dms_multi_window_key_gate) is
    # the one-shot gate's projection + norm: part of the mw policy, as in the retrofit
    key_gate = getattr(model.config, "dms_multi_window_key_gate", False)
    enabled = []
    for name, parameter in wrapped.named_parameters():
        policy_trainable = arm == "mw" and (
            _ATOM_MULTI_WINDOW_PATTERN in name or (key_gate and _ATOM_PROJ_ALPHA_PATTERN in name)
        )
        family = None
        if "lora_" in name:
            family = "lora"
        elif policy_trainable:
            family = "scorer"
        elif id(parameter) in embedding_parameter_ids and config.train_embeddings:
            family = "embedding"
        elif id(parameter) in normalization_parameter_ids:
            family = "normalization"
        parameter.requires_grad = family is not None
        if family is not None:
            setattr(parameter, _EXTEND_FAMILY_ATTR, family)
            enabled.append(name)

    for target, matches in expected_modules.items():
        lora_a = [
            name
            for name in enabled
            if f".{target}.lora_A." in name
        ]
        lora_b = [
            name
            for name in enabled
            if f".{target}.lora_B." in name
        ]
        if len(lora_a) != len(matches) or len(lora_b) != len(matches):
            raise RuntimeError(
                f"LoRA target {target!r}: expected {len(matches)} A/B pairs, "
                f"got {len(lora_a)} A and {len(lora_b)} B"
            )
    gate_only = getattr(model.config, "dms_multi_window_gate_only", False)
    required_policy_pattern = {
        "mw": _ATOM_PROJ_ALPHA_PATTERN if gate_only else _ATOM_MULTI_WINDOW_PATTERN,
        "dense": None,
    }[arm]
    if required_policy_pattern is not None and not any(
        required_policy_pattern in name for name in enabled
    ):
        raise RuntimeError(f"extend {arm} arm has no trainable eviction policy")
    enabled_parameters = [
        parameter for parameter in wrapped.parameters() if parameter.requires_grad
    ]
    enabled_families = {
        getattr(parameter, _EXTEND_FAMILY_ATTR, None)
        for parameter in enabled_parameters
    }
    required_families = {"lora", "normalization"}
    if config.train_embeddings:
        required_families.add("embedding")
    if arm == "mw":
        required_families.add("scorer")
    missing_families = required_families - enabled_families
    if missing_families:
        raise RuntimeError(
            f"extend {arm} arm has no trainable {sorted(missing_families)} parameters"
        )
    logger.info(
        "Enabled extend-stage LoRA + input embedding + normalizations + policy "
        f"parameters: {sum(parameter.numel() for parameter in enabled_parameters):,}"
    )
    return wrapped


def enable_full_finetune(model: PreTrainedModel, config: ChunkedTrainingConfig) -> PreTrainedModel:
    """Full fine-tuning: every base-model parameter trains (optimizer family
    "base", the trainer's learning rate), with the eviction policy ("scorer")
    in the mw arm; the model stays unwrapped. ``config.retrofit``: the base
    stays frozen and the policy alone trains."""
    arm = config.effective_arm
    key_gate = getattr(model.config, "dms_multi_window_key_gate", False)
    gate_only = getattr(model.config, "dms_multi_window_gate_only", False)
    for name, parameter in model.named_parameters():
        if "dms_" not in name:
            family = None if config.retrofit else "base"
        elif arm == "mw":
            family = "scorer" if _ATOM_MULTI_WINDOW_PATTERN in name or (
                (key_gate or gate_only) and _ATOM_PROJ_ALPHA_PATTERN in name) else None
        else:
            family = None
        parameter.requires_grad = family is not None
        if family is not None:
            setattr(parameter, _EXTEND_FAMILY_ATTR, family)
    if arm == "mw" and not any(
        getattr(p, _EXTEND_FAMILY_ATTR, None) == "scorer" for p in model.parameters() if p.requires_grad
    ):
        raise RuntimeError(f"extend {arm} arm has no trainable eviction policy")
    logger.info(
        f"{'Retrofit (policy only)' if config.retrofit else 'Full fine-tuning'}: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters"
    )
    return model


def get_tokenizer(model_args: ModelArguments) -> PreTrainedTokenizer:
    """Load a tokenizer for the specified model.

    Args:
        model_args: Model arguments containing the model path.

    Returns:
        Loaded tokenizer instance.
    """
    source = model_args.tokenizer_name_or_path or model_args.model_name_or_path
    logger.info(f"Loading tokenizer from {source}")
    return AutoTokenizer.from_pretrained(source)


# =============================================================================
# gate noise generation and schedule
# =============================================================================


def get_gumbel_dist(dtype, device):
    """Get the Gumbel distribution for eviction."""
    return torch.distributions.gumbel.Gumbel(
        loc=torch.tensor(0.0, dtype=dtype, device=device),
        scale=torch.tensor(1.0, dtype=dtype, device=device),
        validate_args=None,
    )


def str_to_seed(text: str):
    """Convert a string to a seed."""
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32 - 1)


def sample_dms_logistic_noise(
    dist,
    device: torch.device,
    sample_shape: tuple[int, ...],
    seed_text: str,
) -> torch.Tensor:
    """Sample deterministic Logistic noise as a difference of two Gumbels."""
    fork_devices = []
    if device.type == "cuda":
        fork_devices = [
            device.index if device.index is not None else torch.cuda.current_device()
        ]
    with torch.random.fork_rng(devices=fork_devices, enabled=True):
        seed = str_to_seed(seed_text)
        torch.manual_seed(seed)
        a, b = [dist.sample(sample_shape=sample_shape).bfloat16() for _ in range(2)]
        noise = a - b

    return noise


def get_dms_noise(dist, device: torch.device, dms_state: AtomTrainingStateAux):
    """Get the Gumbel-difference noise for one-shot eviction.

    Uses current process index, gradient accumulation step and current step
    to seed the random number generator. The shape of the noise is the same as the shape of the KV cache.
    """
    seed_text = (
        f"{dms_state.process_index}_{dms_state.grad_acc_step}_{dms_state.current_step}"
    )
    return sample_dms_logistic_noise(
        dist=dist,
        device=device,
        sample_shape=dms_state.kv_cache_shape,
        seed_text=seed_text,
    )


def get_multi_window_dms_noise(
    dist,
    device: torch.device,
    dms_state: AtomTrainingStateAux,
    window_size: int,
) -> torch.Tensor | None:
    """Get Gumbel-difference noise for multi-window eviction keep logits."""
    assert window_size > 0, f"window_size: {window_size} is not positive"
    seq_len = dms_state.kv_cache_shape[-1]
    if seq_len <= window_size:
        return None
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )
    num_windows = seq_len // window_size - 1
    if num_windows == 0:
        return None
    seed_text = (
        f"{dms_state.process_index}_{dms_state.grad_acc_step}_"
        f"{dms_state.current_step}_multi_window"
    )
    return sample_dms_logistic_noise(
        dist=dist,
        device=device,
        sample_shape=(*dms_state.kv_cache_shape, num_windows),
        seed_text=seed_text,
    )


def get_shared_multi_window_dms_noise(
    dms_state: AtomTrainingStateAux,
    window_size: int,
) -> torch.Tensor | None:
    """One draw per key shared by all of its crossings: the one-shot gate's own draw with
    the sign flipped (a keep logit, where the one-shot gate's is a close logit). The
    training rule is then the evaluation rule on keep logits shifted by one per-key
    logistic offset, as for the one-shot gate: a key's chance of closure at a constant
    keep logit does not grow with its number of crossings, and the one-shot gate's
    training decisions are a special case (first crossing its logit, later ones higher)."""
    assert window_size > 0, f"window_size: {window_size} is not positive"
    seq_len = dms_state.kv_cache_shape[-1]
    if seq_len <= window_size:
        return None
    assert seq_len % window_size == 0, (
        f"seq_len: {seq_len} is not divisible by window_size: {window_size}"
    )
    assert dms_state.noise is not None and dms_state.noise.size() == dms_state.kv_cache_shape, (
        "the shared multi-window noise needs the one-shot draw (dms_state.noise)"
    )
    num_windows = seq_len // window_size - 1
    return (-dms_state.noise).unsqueeze(-1).expand(*dms_state.noise.size(), num_windows)


def dms_schedule(
    step: int,
    training_args: TrainingArguments,
    dms_initial_cr,
    dms_final_cr,
    dms_final_step: int | None = None,
):
    """Given the current training step, compute the compression schedule.

    Returns the target fraction of eviction key-value pairs to evict and the compression ratio.
    """
    if dms_final_step is not None:
        max_steps = dms_final_step
    else:
        max_steps = training_args.max_steps

    progress = min(step / max_steps, 1.0)

    cr = dms_initial_cr + (dms_final_cr - dms_initial_cr) * progress

    frac = 1 / cr

    target = 1 - frac  # what fraction of gates to close

    return target, cr


# =============================================================================
# Trainer state (replaces module-level globals)
# =============================================================================


# logged per process as gl_rank<r>_<name> beside the mean over the processes
PER_RANK_LOG_KEYS = ("detached_span_lm_loss", "detached_lm_loss", "distil_loss")


class AtomTrainerState:
    """Encapsulates training state shared between the trainer and the combined model.

    Usage:
        state = AtomTrainerState()
        combined_model = CombinedModel(..., trainer_state=state)
        trainer = ModifiedTrainer(trainer_state=state, ...)
        state.set_trainer(trainer)
    """

    def __init__(self):
        """Initialize with no trainer (set later after trainer construction)."""
        self.trainer: Trainer | None = None
        self._log_sums: dict[str, float] = {}
        self._log_counts: dict[str, int] = {}
        self._ever_carried_max: float | None = None
        self.grad_acc_step: int = 0
        # the rank probe runs its step under one noise seed on every process
        self.process_index_override: int | None = None

    def set_trainer(self, trainer: Trainer):
        """Set the HF trainer after construction."""
        self.trainer = trainer

    @property
    def step(self) -> int:
        """Get the current global training step."""
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        return self.trainer.state.global_step

    @property
    def process_index(self) -> int:
        """Get the process index in distributed training."""
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        if self.process_index_override is not None:
            return self.process_index_override
        return self.trainer.args.process_index

    def reset_grad_acc_step(self):
        """Update the gradient accumulation step."""
        self.grad_acc_step = 0
        self.reset_logs()

    def increment_grad_acc_step(self):
        """Increment the gradient accumulation step."""
        self.grad_acc_step += 1

    def update_logs(self, logs: dict[str, float]):
        """Accumulate every microbatch contributing to an optimizer step.

        Raw ``__sum_`` counters are added.  Other scalar diagnostics are
        averaged over the contributing microbatches.  The old assignment
        semantics silently made dashboards describe only the last sequence
        in each gradient-accumulation step.
        """
        for name, value in logs.items():
            scalar = float(value)
            self._log_sums[name] = self._log_sums.get(name, 0.0) + scalar
            self._log_counts[name] = self._log_counts.get(name, 0) + 1

    def reset_logs(self) -> None:
        self._log_sums.clear()
        self._log_counts.clear()
        self._ever_carried_max = None

    def update_ever_carried_max(self, value: float) -> None:
        """The step's largest per-row share of tokens ever carried (log()
        reduces it with a max across ranks)."""
        current = self._ever_carried_max
        self._ever_carried_max = value if current is None else max(current, value)

    @property
    def logs(self) -> dict[str, float]:
        materialized = {}
        for name, total in self._log_sums.items():
            if name.startswith("__sum_"):
                materialized[name] = total
            else:
                materialized[name] = total / self._log_counts[name]
        return materialized

    @property
    def should_log_this_step(self) -> bool:
        """Whether custom eviction metrics should be computed for the current step."""
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        if self.trainer.args.logging_strategy.value != "steps":
            return False
        logging_steps = self.trainer.args.logging_steps
        if isinstance(logging_steps, float) and logging_steps < 1:
            logging_steps = max(1, int(self.trainer.args.max_steps * logging_steps))
        logging_steps = int(logging_steps)
        next_global_step = self.trainer.state.global_step + 1
        return logging_steps > 0 and next_global_step % logging_steps == 0


class AtomGradAccCallback(TrainerCallback):
    """Callback to track gradient accumulation steps for gate noise seeding."""

    def __init__(self, trainer_state: AtomTrainerState):
        """Initialize with a reference to the shared trainer state."""
        self.trainer_state = trainer_state

    def on_step_begin(self, *args, **kwargs):
        """Reset the gradient accumulation step on new step."""
        self.trainer_state.reset_grad_acc_step()

    def on_substep_end(self, *args, **kwargs):
        """Increment the gradient accumulation step on substep end."""
        self.trainer_state.increment_grad_acc_step()


def configure_chunked_fsdp_mixed_precision(args: TrainingArguments) -> bool:
    """Keep recurrent bookkeeping in fp32 across FSDP1 module boundaries, and
    the accumulated gradient in fp32. True when it installed the policy.

    Accelerate normally builds an FSDP ``MixedPrecision`` policy whose root
    wrapper recursively casts every floating-point forward input.  The
    extend trainer passes detached fp32 log-retention tensors through nested
    decoder-layer inputs; casting those tensors to bf16 both violates the
    recurrence invariant and loses retention precision.  Autocast and the
    policy's parameter dtype still provide bf16/fp16 model compute, so only
    automatic *input* casting is disabled here.

    While FSDP1's gradient synchronization is suppressed (``no_sync``) it sums
    each backward into the unsharded gradient in the policy's parameter dtype:
    a step of many chunk backwards summed in bf16 rounds the late terms away.
    So every micro-batch synchronizes (``sync_each_batch``) and so does every
    chunk backward (the trainer's ``sync_every_backward``): each backward's
    gradient is reduced once and accumulated into the fp32 shard.
    """
    plugin_args = getattr(args, "fsdp_plugin_args", None)
    if not plugin_args or int(plugin_args.get("fsdp_version", 2)) != 1:
        return False
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }.get(getattr(args, "mixed_precision", "no"))
    if dtype is None:
        return False
    accelerator_config = getattr(args, "accelerator_config", None)
    if accelerator_config is not None:
        accelerator_config.gradient_accumulation_kwargs = {
            **(accelerator_config.gradient_accumulation_kwargs or {}), "sync_each_batch": True}

    from torch.distributed.fsdp import MixedPrecision

    plugin_args["mixed_precision_policy"] = MixedPrecision(
        param_dtype=dtype,
        reduce_dtype=dtype,
        buffer_dtype=dtype,
        cast_forward_inputs=False,
        cast_root_forward_inputs=False,
    )
    return True


def _reset_fsdp_post_backward_hooks(model) -> int:
    """Clear FSDP1's post-backward hook registrations on every flat parameter
    of ``model`` (0 cleared without FSDP).

    FSDP1 registers a flat parameter's reduce-and-reshard hook on the gradient
    accumulator of the first grad-enabled forward and keeps it until a
    backward's final callback; under parameter mixed precision every reshard
    swaps the flat parameter's ``.data`` dtype, which gives every later forward
    a new accumulator the hook never sees. A grad-enabled forward without a
    backward (the exact carry gradient's sweep) therefore leaves a hook that
    the next backward never fires, and that backward's gradient is dropped
    silently. Clearing the stale registration makes the next forward register
    the hook on its own accumulator."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:  # pragma: no cover
        return 0
    cleared = 0
    for module in FSDP.fsdp_modules(model):
        handle = getattr(module, "_handle", None)
        if handle is None:
            continue
        flat_param = handle.flat_param
        state = getattr(flat_param, "_post_backward_hook_state", None)
        if state is not None:
            state[-1].remove()
            delattr(flat_param, "_post_backward_hook_state")
            cleared += 1
        hook = getattr(flat_param, "_post_backward_hook_handle", None)
        if hook is not None:
            hook.remove()
            delattr(flat_param, "_post_backward_hook_handle")
            cleared += 1
    return cleared


def _park_fsdp_sharded_grads(model) -> None:
    """Move every FSDP1 flat parameter's sharded gradient out of ``.grad`` and
    clear the original parameters' gradient views, adding the gradient to the
    one parked before (nothing without FSDP).

    Under the bf16 parameter policy a synchronized backward leaves the fp32
    sharded gradient in ``.grad``, and the next forward unshards the flat
    parameter to bf16: a projection compiled in that forward copies the
    original parameters' base (the flat parameter) with its gradient, which
    dynamo's fake tensor refuses (an fp32 gradient on a bf16 tensor). FSDP
    moves the gradient aside only at the next backward. Parked, the next
    backward reduces into an empty slot and the sum is the parked gradient plus
    the new shard, the addition FSDP's accumulation makes: the gradients bit
    for bit. A gradient whose original parameters' views were all let go (a
    zero_grad(set_to_none=True) after the optimizer step) is let go first, as
    FSDP's root pre-forward lets it go after this hook: never parked."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:  # pragma: no cover
        return
    for module in FSDP.fsdp_modules(model):
        handle = getattr(module, "_handle", None)
        if handle is None:
            continue
        handle._reset_flat_param_grad_info_if_needed()
        if handle.flat_param.grad is None:
            continue
        flat_param = handle.flat_param
        parked = getattr(flat_param, "_dms_parked_grad", None)
        flat_param._dms_parked_grad = flat_param.grad if parked is None else parked.add_(flat_param.grad)
        flat_param.grad = None
        for param in (*(getattr(flat_param, "_params", None) or ()), *(getattr(flat_param, "_shared_params", None) or ())):
            param.grad = None


def _fold_parked_grad(module, *_unused) -> None:
    """Behind FSDP1's post-backward hook of ``module``'s flat parameter: the
    gradient it parked before (_park_fsdp_sharded_grads) is added in place to
    the one the hook has just reduced (``.grad``, or ``_saved_grad_shard``
    when sharded) and let go, so the two whole gradients never coexist past
    one flat parameter. The park's addition with its operands swapped: the
    gradients bit for bit. On FSDP's post-backward stream, behind the
    reduction."""
    flat_param = module._handle.flat_param
    parked = getattr(flat_param, "_dms_parked_grad", None)
    new = getattr(flat_param, "_saved_grad_shard", None) if module._handle.uses_sharded_strategy else flat_param.grad
    if parked is None or new is None:
        return
    stream = module._post_backward_stream
    with module._device_handle.stream(stream):
        new.add_(parked)
    if parked.is_cuda:
        parked.record_stream(stream)
    del flat_param._dms_parked_grad


def _fold_behind_post_backward(module, *_unused) -> None:
    """Forward hook of an FSDP1 module: _fold_parked_grad registered on the
    gradient accumulator FSDP's post-backward hook was registered on, after
    it (a node runs its hooks in registration order), again whenever FSDP
    registers its hook anew. A frozen flat parameter has no accumulator and no
    gradient to fold (its FSDP hook sits on the module's inputs)."""
    flat_param = module._handle.flat_param
    registered = getattr(flat_param, "_post_backward_hook_state", None)
    fold = getattr(flat_param, "_dms_fold_hook", None)
    if registered is None or not flat_param.requires_grad or (fold is not None and fold[0] is registered):
        return
    if fold is not None:
        fold[1].remove()
    flat_param._dms_fold_hook = (registered, registered[0].register_hook(functools.partial(_fold_parked_grad, module)))


@contextmanager
def _sharded_grads_parked(model, active: bool):
    """While active, every forward of ``model`` first parks the gradient
    (_park_fsdp_sharded_grads) and each post-backward hook adds it to the new
    one (_fold_parked_grad); on a normal exit the parked gradient is the flat
    parameters' ``.grad`` again, with the original parameters' views, for the
    optimizer."""
    if not active:
        yield
        return
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    modules = [module for module in FSDP.fsdp_modules(model) if module._handle is not None]
    hooks = [model.register_forward_pre_hook(lambda _module, _args: _park_fsdp_sharded_grads(model))]
    hooks += [module.register_forward_hook(_fold_behind_post_backward) for module in modules]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        for module in modules:
            fold = getattr(module._handle.flat_param, "_dms_fold_hook", None)
            if fold is not None:
                fold[1].remove()
                del module._handle.flat_param._dms_fold_hook
    _park_fsdp_sharded_grads(model)  # the last backward's shard

    for module in FSDP.fsdp_modules(model):
        handle = getattr(module, "_handle", None)
        parked = None if handle is None else getattr(handle.flat_param, "_dms_parked_grad", None)
        if parked is None:
            continue
        del handle.flat_param._dms_parked_grad
        handle.flat_param.grad = parked
        if handle._use_orig_params:
            handle._use_sharded_grad_views()


class ModifiedTrainer(Trainer):
    """Modified Trainer class that gathers eviction logs across distributed processes."""

    def __init__(
        self,
        trainer_state: AtomTrainerState,
        chunked_training_config: ChunkedTrainingConfig | None = None,
        source_names: list[str] | None = None,
        **kwargs,
    ):
        """Initialize with a reference to the shared trainer state.

        source_names: the blend's dataset names, indexed by the batch's
        dms_source (one sample per row); the chunked step logs the CE per
        source.
        """
        sync_every_backward = chunked_training_config is not None and configure_chunked_fsdp_mixed_precision(
            kwargs["args"])
        super().__init__(**kwargs)
        # each chunk backward reduces its gradient (configure_chunked_fsdp_mixed_precision)
        self.sync_every_backward = sync_every_backward
        self.trainer_state = trainer_state
        self.chunked_training_config = chunked_training_config
        self.source_names = source_names
        self.add_callback(AtomGradAccCallback(trainer_state))

    def _shared_prompt_layout(self, inputs, input_ids, attention_mask, chunk_size, num_chunks):
        """A shared-prompt micro-batch's schedule, the same count of forwards on every
        rank: (p, valid tokens, last chunks, order, ends). The shared prefix is the p
        whole chunks before the earliest completion start on any rank; row i of
        ``order`` (the rows by length) runs to chunk ends[i], the longest i-th row's
        last chunk on any rank."""
        config = self.chunked_training_config
        rows = input_ids.size(0)
        assert rows == config.shared_prompt_groups, ("rows per micro-batch", rows, config.shared_prompt_groups)
        # a row's completion starts at its first supervised position (rollout rows: the
        # assistant mask is the completion)
        distill = inputs.get("distill_mask")
        assert distill is not None and bool(distill.any(dim=1).all()), "shared_prompt_groups needs a supervised completion per row"
        starts = distill.int().argmax(dim=1)
        start = int(starts.min())
        assert start > 0 and bool((starts == start).all()), ("completion starts of one group", starts.tolist())
        assert bool((input_ids[:, :start] == input_ids[:1, :start]).all()), "the rows of a group must share their prompt"
        assert bool(attention_mask[:, :start].all())
        valid_tokens = attention_mask.sum(dim=1)
        for r in range(rows):
            assert bool(attention_mask[r, : int(valid_tokens[r])].all()), "exact_carry_gradient needs right-padded rows"
        # the shared chunks predict targets up to their end: they stop before the
        # position that predicts the first completion token (a row's own target)
        prefix_chunks = torch.tensor((start - 1) // chunk_size, device=input_ids.device)
        if dist.is_initialized():
            dist.all_reduce(prefix_chunks, op=dist.ReduceOp.MIN)
        p = int(prefix_chunks)
        assert 0 <= p < num_chunks, (p, num_chunks)
        # the rows in order of length, each run to its own last chunk: position i
        # runs to the longest i-th row on any rank (the FSDP collectives match
        # across ranks; a row's chunks past its own end are padding)
        last_chunks = (valid_tokens.clamp_min(1) - 1) // chunk_size
        order = torch.argsort(last_chunks, stable=True)
        ends = last_chunks[order].clone()
        if dist.is_initialized():
            dist.all_reduce(ends, op=dist.ReduceOp.MAX)
        assert p <= int(ends.min()) and int(ends.max()) < num_chunks, (p, ends.tolist(), num_chunks)
        return p, valid_tokens, last_chunks, order, ends

    def _shared_prompt_spans(self, inputs, input_ids, attention_mask, chunk_size, window):
        """The mw group step's schedule, the same forwards on every rank: (spans, p,
        valid tokens, order, ends). ``spans``: the chunks as (start, end). The first p
        are the shared prefix, every chunk_size from 0 to the last window multiple at or
        before the position that predicts the first completion token (the least on any
        rank), the last cut there, so a row re-runs at most a window of prompt tokens;
        the rows' chunks follow, every chunk_size from there to the sequence's end (cut
        by it). Row i of ``order`` (the rows by length) runs spans[p : ends[i] + 1], the
        longest i-th row's on any rank."""
        seq_len = input_ids.size(1)
        # the dense step's layout in window units: the shared windows and each row's last window
        shared, valid_tokens, _last, order, last_windows = ModifiedTrainer._shared_prompt_layout(
            self, inputs, input_ids, attention_mask, window, seq_len // window
        )
        prefix = shared * window
        spans = [(start, min(start + chunk_size, prefix)) for start in range(0, prefix, chunk_size)]
        p = len(spans)
        spans += [(start, min(start + chunk_size, seq_len)) for start in range(prefix, seq_len, chunk_size)]
        ends = p + ((last_windows + 1) * window - 1 - prefix) // chunk_size
        return spans, p, valid_tokens, order, ends

    def _kv_where(self, label: str) -> list | None:
        """The list that takes one compared chunk's per-layer counts of differing
        elements (the contract check's step only)."""
        where = getattr(self, "_exact_kv_where", None)
        if where is None:
            return None
        where.append((label, []))
        return where[-1][1]

    def _exact_shared_prefix(
        self, model, inputs, input_ids, attention_mask, chunk_size, num_chunks, contract_check, kv_mismatch, kv_max_abs
    ):
        """The exact carry gradient over a micro-batch of rows that share one
        prompt (dense arm): the shared prefix, the whole chunks before the
        earliest completion start on any rank, is swept and recomputed once,
        each row's completion chunks are swept and recomputed from its carry
        (the row's own carry and accumulators live only while the row runs),
        and the prefix's reverse pass takes the carry gradient summed over the
        rows. The gradient equals the sum over rows of the single-row exact
        gradients, each divided by the group size; every rank runs the same
        number of forwards and backwards (the prefix length and each row
        position's chunk count are global)."""
        from types import SimpleNamespace

        config = self.chunked_training_config
        rows = input_ids.size(0)
        p, valid_tokens, last_chunks, order, ends = ModifiedTrainer._shared_prompt_layout(
            self, inputs, input_ids, attention_mask, chunk_size, num_chunks
        )
        prefix = p * chunk_size
        scale = 1.0 / rows

        def row(tensor, r):
            return None if tensor is None else tensor[r : r + 1]

        def forward(r, chunk_start, carried, reverse, floor=None):
            return model(
                input_ids=input_ids[r : r + 1, chunk_start : chunk_start + chunk_size],
                attention_mask=attention_mask[r : r + 1, chunk_start : chunk_start + chunk_size],
                sequence_input_ids=input_ids[r : r + 1],
                sequence_attention_mask=attention_mask[r : r + 1],
                distill_mask=row(inputs.get("distill_mask"), r),
                dms_sample_id=row(inputs.get("dms_sample_id"), r),
                ce_normalizer=row(inputs.get("dms_ce_normalizer"), r),
                pg_old_logp=row(inputs.get("dms_pg_old_logp"), r),
                pg_advantage=row(inputs.get("dms_pg_advantage"), r),
                pg_has=row(inputs.get("dms_pg_has"), r),
                chunk_start=chunk_start,
                carried_states=carried,
                **({"own_kv": True} if reverse else {}),
                **({} if floor is None else {"pg_log_ratio_floor": floor}),
            )

        # rollout correction: a row's least log-ratio, from its sweep and then its last chunk
        rollout_is = config.policy_gradient_rollout_is is not None

        def lowered(floor, out):
            return out.pg_row_min_log_ratio if floor is not None and out.pg_row_min_log_ratio is not None else floor

        total_loss = input_ids.new_zeros((), dtype=torch.float32)
        totals = SimpleNamespace(
            total_loss=total_loss, total_lm_loss=total_loss.clone(), total_row_lm_loss=total_loss.new_zeros(rows),
            total_dense=total_loss.clone(), total_active=total_loss.clone(), interaction_normalizer=None,
            total_entropy_sum=total_loss.clone(), total_entropy_tokens=total_loss.clone(),
            total_pg={name: total_loss.clone() for name in _PG_STAT_NAMES}, last_output=None,
            kv_mismatch=kv_mismatch, kv_max_abs=kv_max_abs,
        )
        first_backward_checked = False

        def account(output, r, weight):
            loss = output.loss.mean() if self.args.n_gpu > 1 else output.loss
            totals.total_loss = totals.total_loss + loss.detach().float() * weight
            totals.total_lm_loss = totals.total_lm_loss + output.lm_loss.detach().float() * weight
            if output.token_entropy_sum is not None:
                totals.total_entropy_sum = totals.total_entropy_sum + output.token_entropy_sum.detach().float()
                totals.total_entropy_tokens = totals.total_entropy_tokens + output.token_entropy_tokens.detach().float()
            if output.policy_gradient_stats is not None:
                for name in _PG_STAT_NAMES:
                    totals.total_pg[name] = totals.total_pg[name] + output.policy_gradient_stats[name].detach().float()
            if r is not None and inputs.get("dms_source") is not None:
                totals.total_row_lm_loss[r] = totals.total_row_lm_loss[r] + output.row_lm_loss.float().squeeze(0)
            totals.total_dense = totals.total_dense + output.dense_interactions.detach().float()
            totals.total_active = totals.total_active + output.active_interactions.detach().float()
            if totals.interaction_normalizer is None:
                totals.interaction_normalizer = output.interaction_normalizer
            return loss

        def backward(pending, last):
            nonlocal first_backward_checked
            backward_kwargs = {}
            if getattr(self.accelerator.distributed_type, "name", "") == "DEEPSPEED":
                backward_kwargs["scale_wrt_gas"] = False
            sync = last or getattr(self, "sync_every_backward", False)
            with (nullcontext() if sync else self.accelerator.no_sync(model)), record_function("chunk_backward"):
                self.accelerator.backward(pending, **backward_kwargs)
            if contract_check and not first_backward_checked:
                first_backward_checked = True
                # a parameter with no element on this rank (FSDP's sharded views after a synchronized
                # backward) holds no gradient
                missing = [n for n, q in model.named_parameters() if q.requires_grad and q.grad is None and q.numel()]
                if missing:
                    raise RuntimeError(
                        f"exact carry gradient: the first backward left {len(missing)} trainable parameters without a "
                        f"gradient (first: {missing[0]}); under FSDP this is a post-backward hook that did not fire"
                    )

        def check(own_kv, stored, local_start):
            if not contract_check:
                return
            differing, max_abs = dense_carry_reproduction(own_kv, stored, local_start, ModifiedTrainer._kv_where(self, f"position {local_start}"))
            totals.kv_mismatch = totals.kv_mismatch + differing
            totals.kv_max_abs = torch.maximum(totals.kv_max_abs, max_abs)

        accum = self.current_gradient_accumulation_steps
        # the shared prefix's sweep (grad mode, the reverse pass's carry flags: one compiled graph)
        shared_stored = None
        with torch.enable_grad(), self.compute_loss_context_manager(), record_function("chunk_sweep"):
            for k in range(p):
                carried = None if shared_stored is None else same_graph_carry(shared_stored, dense=True)
                out = forward(0, k * chunk_size, carried, reverse=False)
                shared_stored = out.carried_states
                out = None
        _reset_fsdp_post_backward_hooks(model)
        shared_grads = None if shared_stored is None else [
            (torch.zeros_like(state.keys, dtype=torch.float32), torch.zeros_like(state.values, dtype=torch.float32))
            for state in shared_stored
        ]

        def entering(own_stored, own_grads, chunk_start, accumulate):
            """The carry entering a completion chunk: the shared prefix and the row's own slots before it."""
            if chunk_start == 0:
                return None
            if shared_stored is None:  # no shared chunk: the row's own carry alone
                n = min(chunk_start, own_stored[0].capacity)
                return reverse_recompute_carry(own_stored, own_grads, n) if accumulate else same_graph_carry(
                    [CarriedLayerState(keys=st.keys[:, :, :n], values=st.values[:, :, :n], validity=st.validity[:, :, :n],
                                       orig_pos=st.orig_pos[:, :, :n], log_retention=st.log_retention[:, :, :n],
                                       log_retention_prev=st.log_retention_prev[:, :, :n]) for st in own_stored], dense=True)
            n_own = 0 if own_stored is None else min(chunk_start - prefix, own_stored[0].capacity)
            return reverse_recompute_carry_pair(
                shared_stored, own_stored, prefix + n_own,
                shared_grads if accumulate else None, (own_grads if accumulate else None) if n_own else None,
            )

        for i in range(rows - 1, -1, -1):
            r, end, last_chunk = int(order[i]), int(ends[i]), int(last_chunks[int(order[i])])
            # the row's sweep: every chunk before its end (the reverse pass reads a
            # carry in every chunk after the prefix, padding chunks included)
            own_stored = None
            floor = input_ids.new_full((1,), float("inf"), dtype=torch.float32) if rollout_is else None
            with torch.enable_grad(), self.compute_loss_context_manager(), record_function("chunk_sweep"):
                for k in range(p, end):
                    out = forward(r, k * chunk_size, entering(own_stored, None, k * chunk_size, accumulate=False),
                                  reverse=False, floor=floor)
                    own_stored = own_carry_slice(out.carried_states, prefix)
                    floor = lowered(floor, out)
                    out = None
            _reset_fsdp_post_backward_hooks(model)
            own_grads = None if own_stored is None else [
                (torch.zeros_like(state.keys, dtype=torch.float32), torch.zeros_like(state.values, dtype=torch.float32))
                for state in own_stored
            ]
            # the row's reverse pass: its chunks last to first
            for k in range(end, p - 1, -1):
                chunk_start = k * chunk_size
                with self.compute_loss_context_manager(), record_function("chunk_forward"):
                    out = forward(r, chunk_start, entering(own_stored, own_grads, chunk_start, accumulate=True),
                                  reverse=True, floor=floor)
                floor = lowered(floor, out)
                loss = account(out, r, scale)
                pending = loss * (scale / accum)
                if k < last_chunk:  # later valid chunks read this chunk's own keys and values
                    assert out.own_kv is not None
                    check(out.own_kv, own_stored, chunk_start - prefix)
                    pending = pending + reverse_recompute_injection(out.own_kv, own_grads, chunk_start - prefix)
                last = p == 0 and i == 0 and k == p
                backward(pending, last)
                totals.last_output = out
                out = None
            own_stored = own_grads = None
        # the shared prefix's reverse pass with the rows' summed carry gradient
        for k in range(p - 1, -1, -1):
            chunk_start = k * chunk_size
            carried = None if chunk_start == 0 else reverse_recompute_carry(shared_stored, shared_grads, chunk_start)
            with self.compute_loss_context_manager(), record_function("chunk_forward"):
                out = forward(0, chunk_start, carried, reverse=True)
            # a shared chunk's own loss is every row's (the mean over rows of identical terms)
            loss = account(out, None, 1.0)
            assert out.own_kv is not None
            check(out.own_kv, shared_stored, chunk_start)
            pending = loss * (1.0 / accum) + reverse_recompute_injection(out.own_kv, shared_grads, chunk_start)
            backward(pending, last=(k == 0))
            totals.last_output = out
            out = None
        return totals

    def _exact_shared_prefix_mw(
        self, model, inputs, input_ids, attention_mask, chunk_size, num_chunks, contract_check, kv_mismatch, kv_max_abs
    ):
        """The mw exact carry gradient over a micro-batch of rows that share one
        prompt, on _shared_prompt_spans' chunks (the shared prefix up to the last
        window multiple before the answers). The prompt keys draw their gate noise
        from the group's seed, so the shared
        prefix's chunks and the carry entering chunk p are one computation for
        every row: the hinge's no-grad pass, the sweep and the reverse pass run
        them once, each row's chunks run from that carry, and the prefix's
        reverse pass takes the carry's accumulators summed over the rows. Under
        eval_rule_forward the training passes run the evaluation rule's forward,
        so there is no pre-pass: the sweep gives each row's reads but its last
        chunk's, which that chunk's reverse forward adds before it gates the
        row (memory_reads_hinge_active as a function of its own reads). A
        shared chunk's reads term is the mean over rows of each row's (its noisy
        reads over the row's dense count, gated by the row's hinge). The
        gradient equals the mean over rows of each row's exact gradient on the
        same chunks (at epsilon 0, of each row's one-chunk gradient)."""
        from types import SimpleNamespace

        extend_model = getattr(self, "model", model)
        assert getattr(extend_model, "memory_reads_hinge", False), "the mw group step trains the memory-reads hinge"
        rows = input_ids.size(0)
        spans, p, valid_tokens, order, ends = ModifiedTrainer._shared_prompt_spans(
            self, inputs, input_ids, attention_mask, chunk_size, extend_model.student_model.config.dms_window_size
        )
        # the rows' schedule on the host, in one read
        order, ends, lengths = torch.stack([order, ends, valid_tokens]).tolist()
        # the rows' ids on the host, read once: each chunk's forward takes its row's as an int
        sample_ids = inputs["dms_sample_id"].tolist()
        assert all(sample_id // rows == sample_ids[0] // rows for sample_id in sample_ids), (
            "the rows of a group share its prompt noise seed (sample_id // shared_prompt_groups)", sample_ids
        )
        scale = 1.0 / rows
        accum = self.current_gradient_accumulation_steps
        # each row's reads normaliser (the model's, from its sequence mask): a shared
        # chunk runs on row 0, whose reads share is over row 0's
        dense_counts = compute_masked_dense_causal_interactions(attention_mask)
        to_row = dense_counts[0] / dense_counts

        def row(tensor, r):
            return None if tensor is None else tensor[r : r + 1]

        def forward(r, k, carried, **kwargs):
            start, end = spans[k]
            return model(
                input_ids=input_ids[r : r + 1, start:end],
                attention_mask=attention_mask[r : r + 1, start:end],
                sequence_input_ids=input_ids[r : r + 1],
                sequence_attention_mask=attention_mask[r : r + 1],
                distill_mask=row(inputs.get("distill_mask"), r),
                dms_sample_id=sample_ids[r : r + 1],
                chunk_start=start,
                carried_states=carried,
                **({} if kwargs.get("memory_reads_prepass") else dict(
                    ce_normalizer=row(inputs.get("dms_ce_normalizer"), r),
                    pg_old_logp=row(inputs.get("dms_pg_old_logp"), r),
                    pg_advantage=row(inputs.get("dms_pg_advantage"), r),
                    pg_has=row(inputs.get("dms_pg_has"), r),
                )),
                **kwargs,
            )

        # rollout correction: each row's least log-ratio, from its sweep and then its last chunk
        floors = (
            input_ids.new_full((rows,), float("inf"), dtype=torch.float32)
            if self.chunked_training_config.policy_gradient_rollout_is is not None else None
        )

        def floor_kwargs(r):
            return {} if floors is None or r is None else {"pg_log_ratio_floor": floors[r : r + 1]}

        def lower_floor(r, out):
            if floors is not None and r is not None and out.pg_row_min_log_ratio is not None:
                floors[r] = out.pg_row_min_log_ratio.detach().float().squeeze(0)

        eval_reads = input_ids.new_zeros(rows, dtype=torch.float32)
        merged = self.chunked_training_config.eval_rule_forward
        if not merged:
            # the hinge's no-grad pass: each row's evaluation-rule reads over the whole row
            with torch.no_grad(), self.compute_loss_context_manager():
                shared_carry = None
                for k in range(p):
                    out = forward(0, k, shared_carry, memory_reads_prepass=True)
                    eval_reads = eval_reads + out.eval_memory_reads_loss.float() * to_row
                    shared_carry = out.carried_states
                for i in range(rows):
                    r, carry = order[i], shared_carry
                    for k in range(p, ends[i] + 1):
                        out = forward(r, k, carry, memory_reads_prepass=True)
                        eval_reads[r] = eval_reads[r] + out.eval_memory_reads_loss.float().squeeze(0)
                        carry = out.carried_states
                out = shared_carry = carry = None
        target_frac, _target_cr = extend_model.dms_schedule(extend_model.trainer_state.step)
        target_reads = reads_law_target(1.0 - target_frac, valid_tokens, self.chunked_training_config.reads_law_anchor,
                                        self.chunked_training_config.reads_law_exponent_at(extend_model.trainer_state.step))
        hinge_weight = extend_model.student_model.config.dms_memory_reads_loss_weight

        # the training passes' row gates: a row's loss and hinge are scaled by 1 / rows;
        # a shared chunk's gate is the mean over rows of each row's, over its own reads
        # normaliser. relu: a row exactly at the target passes no gradient
        def gate_of(r):
            return (eval_reads[r : r + 1] > target_reads[r : r + 1]).float()

        def last_gate(r):
            def gate(own_reads):
                eval_reads[r] += own_reads.detach().float().squeeze(0)
                return gate_of(r)
            return gate

        def take_reads(r, sweep_out):
            if r is None:  # a shared chunk (run on row 0): every row's, over its own normaliser
                eval_reads.add_(sweep_out.eval_memory_reads_loss.float() * to_row)
            else:
                eval_reads[r] += sweep_out.eval_memory_reads_loss.float().squeeze(0)

        total_loss = input_ids.new_zeros((), dtype=torch.float32)
        totals = SimpleNamespace(
            total_loss=total_loss, total_lm_loss=total_loss.clone(), total_row_lm_loss=total_loss.new_zeros(rows),
            total_dense=total_loss.clone(), total_active=total_loss.clone(), interaction_normalizer=None,
            total_entropy_sum=total_loss.clone(), total_entropy_tokens=total_loss.clone(),
            total_pg={name: total_loss.clone() for name in _PG_STAT_NAMES}, last_output=None,
            kv_mismatch=kv_mismatch, kv_max_abs=kv_max_abs, keep_mismatch=None,
            total_boundary_selected=total_loss.clone(), total_boundary_valid=total_loss.clone(),
            ever_carried=None, hinge_eval_reads=eval_reads, hinge_value=None, hinge_target=target_reads,
        )
        first_backward_checked = False

        def account(output, r, weight, copies):
            """copies: the rows a shared chunk stands for (its logged counts)."""
            loss = output.loss.mean() if self.args.n_gpu > 1 else output.loss
            totals.total_loss = totals.total_loss + loss.detach().float() * weight
            totals.total_lm_loss = totals.total_lm_loss + output.lm_loss.detach().float() * weight
            if output.token_entropy_sum is not None:
                totals.total_entropy_sum = totals.total_entropy_sum + output.token_entropy_sum.detach().float()
                totals.total_entropy_tokens = totals.total_entropy_tokens + output.token_entropy_tokens.detach().float()
            if output.policy_gradient_stats is not None:
                for name in _PG_STAT_NAMES:
                    totals.total_pg[name] = totals.total_pg[name] + output.policy_gradient_stats[name].detach().float()
            if r is not None and inputs.get("dms_source") is not None:
                totals.total_row_lm_loss[r] = totals.total_row_lm_loss[r] + output.row_lm_loss.float().squeeze(0)
            totals.total_dense = totals.total_dense + output.dense_interactions.detach().float() * copies
            totals.total_active = totals.total_active + output.active_interactions.detach().float() * copies
            if totals.interaction_normalizer is None:
                totals.interaction_normalizer = output.interaction_normalizer
            return loss

        def boundary_stats(sweep, copies):
            totals.total_boundary_selected = totals.total_boundary_selected + sweep.boundary_selected.float() * copies
            totals.total_boundary_valid = totals.total_boundary_valid + sweep.boundary_valid.float() * copies

        def backward(pending, last):
            nonlocal first_backward_checked
            backward_kwargs = {}
            if getattr(self.accelerator.distributed_type, "name", "") == "DEEPSPEED":
                backward_kwargs["scale_wrt_gas"] = False
            sync = last or getattr(self, "sync_every_backward", False)
            with (nullcontext() if sync else self.accelerator.no_sync(model)), record_function("chunk_backward"):
                self.accelerator.backward(pending, **backward_kwargs)
            if contract_check and not first_backward_checked:
                first_backward_checked = True
                # a parameter with no element on this rank (FSDP's sharded views after a synchronized
                # backward) holds no gradient
                missing = [n for n, q in model.named_parameters() if q.requires_grad and q.grad is None and q.numel()]
                if missing:
                    raise RuntimeError(
                        f"exact carry gradient: the first backward left {len(missing)} trainable parameters without a "
                        f"gradient (first: {missing[0]}); under FSDP this is a post-backward hook that did not fire"
                    )

        # carry_snapshot_chunks: the prefix's first sweep keeps the records of its last segment
        # (the boundaries from ``kept_from``); below it, each boundary's counts and the carry of
        # every ``every``-th boundary with its record (snapshots), from which the reverse pass
        # sweeps the segment above it again
        every = self.chunked_training_config.carry_snapshot_chunks
        kept_from = (p - 1) // every * every if every and p > 0 else 0
        snapshots = {}

        def sweep(r, chunks, stored, records, copies, shared=False, capture=None, kept_from=0):
            """A grad-mode sweep (the reverse pass's carry flags: one compiled graph)
            over ``chunks``, recording each boundary (a row's without the dropped
            keys and values: ``capture(k, carry)`` stores its new tokens'; the
            boundaries up to ``kept_from`` without them too, and those below it let
            go but for their counts and the snapshots); returns the last carry.
            ``copies`` None: a segment swept again, its statistics and reads taken
            by the first sweep."""
            with torch.enable_grad(), self.compute_loss_context_manager(), record_function("chunk_sweep"):
                for k in chunks:
                    kv = capture is None and k >= kept_from
                    out = forward(
                        r, k, None if stored is None else same_graph_carry(stored, dense=False, consume=True),
                        exact_pass="sweep", sweep_dropped_kv=kv, **floor_kwargs(None if shared else r),
                    )
                    lower_floor(None if shared else r, out)
                    stored = out.carried_states
                    records[k + 1] = exact_carry_record(out.candidates, stored, kv=kv)
                    if k + 1 < kept_from:
                        if (k + 1) % every == 0:
                            snapshots[k + 1] = (list(stored), records[k + 1])
                        records.release(k + 1)
                    if capture is not None:
                        capture(k, stored)
                    if copies is not None:
                        boundary_stats(out, copies)
                        if merged:
                            take_reads(None if shared else r, out)
                    out = None
            _reset_fsdp_post_backward_hooks(model)
            return stored

        def reverse(r, k, carried, gate, record, next_grads, kept_new=None, shared=False):
            """Chunk k's reverse forward; returns its loss and the injection of the
            next carry's accumulators (record: the boundary after chunk k; kept_new:
            the stored keys and values of the tokens it took from the chunk, which
            the contract check compares with the recomputed ones)."""
            with self.compute_loss_context_manager(), record_function("chunk_forward"):
                # the chunk's evaluation-rule reads count only where they complete a row's (the gate
                # a function of them); the rows' hinge values come from the sweep
                out = forward(r, k, carried, exact_pass="reverse", memory_reads_hinge_active=gate,
                              eval_reads=callable(gate), **floor_kwargs(None if shared else r))
            lower_floor(None if shared else r, out)
            injection = None
            if record is not None:
                assert out.candidates is not None and out.own_kv is not None, (
                    "reverse recompute needs the chunk's candidates and own keys and values"
                )
                if kept_new is not None:
                    differing, max_abs = exact_carry_reproduction(
                        out.own_kv, kept_new, ModifiedTrainer._kv_where(self, f"{'shared' if shared else f'row {r}'} chunk {k}"))
                    totals.kv_mismatch = differing if totals.kv_mismatch is None else totals.kv_mismatch + differing
                    totals.kv_max_abs = max_abs if totals.kv_max_abs is None else torch.maximum(totals.kv_max_abs, max_abs)
                injection, mismatch = exact_carry_injection(out.candidates, out.own_kv, record, next_grads)
                totals.keep_mismatch = mismatch if totals.keep_mismatch is None else totals.keep_mismatch + mismatch
                if shared and k == 0 and kept_new is not None:
                    chunk_zero.append(([(keys.detach(), values.detach()) for keys, values in out.own_kv], kept_new))
                # the injection holds indices and accumulators only: release the graph tensors' handles
                out.candidates = out.own_kv = None
            return out, injection

        chunk_zero = []

        def store_sums():
            """The contract check's sums of the stores' prompt rows (keys, per layer) and of row 0's tokens."""
            return [float(store[0][: shared_count[layer]].float().sum(dtype=torch.float64))
                    for layer, store in enumerate(stores)] + [float(input_ids[0].sum())]

        def read_chunk_zero(sums, sums_after):
            """The contract check's read of the shared chunk 0 when a rank's reverse pass did not
            reproduce the sweep's keys and values there (chunk 0 enters no carry, so its forward
            runs again on its own): every rank runs the reverse forward and the sweep's forward
            once more, compares the four sets of keys and values at the slots the boundary kept
            and raises with what it found. A second sweep equal to the first: the two passes
            differ. A second sweep equal to the reverse: the model or the stored values changed
            between the passes (the stores' sums say which)."""
            (own, kept), = chunk_zero
            chunk_zero.clear()
            failed = (exact_carry_reproduction(own, kept)[0] > 0).long()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if not int(failed):
                return
            at = [(batch, head, local) for _keys, _values, batch, head, local in kept]
            stored = [(keys, values) for keys, values, *_ in kept]
            positions = [local for *_, local in at]

            def slots(own_kv):
                return [(keys.detach()[index], values.detach()[index]) for (keys, values), index in zip(own_kv, at)]

            with self.compute_loss_context_manager():
                again = forward(0, 0, None, exact_pass="reverse", memory_reads_hinge_active=prefix_gate)
            with torch.enable_grad(), self.compute_loss_context_manager():
                swept = forward(0, 0, None, exact_pass="sweep", sweep_dropped_kv=True)
            swept_kept = [
                exact_carry_kept_new(record, state.packed_kv, record.dropped.size(2))[:2]
                for record, state in zip(exact_carry_record(swept.candidates, swept.carried_states), swept.carried_states)
            ]
            reverse_kv, again_kv = slots(own), slots(again.own_kv)
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            report = "\n".join([
                f"exact carry gradient, rank {rank}: the shared chunk 0 at the slots its boundary kept; the group: "
                f"spans {spans[: p + 2]}, {p} shared, {input_ids.size(1)} tokens padded, rows of "
                f"{lengths} tokens, last chunks {ends}",
                "  the reverse against the sweep: " + exact_carry_difference(reverse_kv, stored, positions),
                "  a second reverse against the first: " + exact_carry_difference(again_kv, reverse_kv, positions),
                "  a second sweep against the first: " + exact_carry_difference(swept_kept, stored, positions),
                "  a second sweep against the reverse: " + exact_carry_difference(swept_kept, reverse_kv, positions),
                f"  the stores' prompt rows and row 0's tokens after the rows' passes: "
                f"{'the sums of the sweep' if sums == sums_after else 'OTHER SUMS than after the sweep'}"
                + ("" if sums == sums_after else f" (layers {[i for i, (a, b) in enumerate(zip(sums, sums_after)) if a != b]}, "
                   f"the last entry the tokens)"),
            ])
            logger.error(report)
            raise RuntimeError(
                "exact carry gradient: the reverse pass does not reproduce the sweep's keys and values of the shared "
                "chunk 0 on some rank\n" + report
            )

        def kept_new_of(records, stores, origins):
            """Per layer the stored keys and values of the tokens a boundary took from
            its chunk (exact_carry_kept_new's form), read from the stores."""
            out = []
            for record, (keys, values, _bias), origin in zip(records, stores, origins):
                source = kept_source_slots(record.keep, record.validity.size(2))
                previous = record.dropped.size(2)
                new = record.validity & (source >= previous)
                batch, head, _slot = new.nonzero(as_tuple=True)
                out.append((keys[origin[new]], values[origin[new]], batch, head, (source - previous)[new]))
            return out

        # the shared prefix's sweep: boundaries 1 .. p, the carry entering chunk p, then held
        # as the sweep left it (packed, every head its own count) with one set of accumulators
        # that every row's reads of the prompt's tokens add to. The stores: per layer one
        # tensor of keys and one of values (and the key-side keep logits), the prompt's carried
        # tokens first, then the tokens of the row at hand that cross a boundary, then free
        # rows for a chunk's; a reverse chunk reads its carry there, row by row
        shared_records = ExactCarryRecords()
        shared_stored = sweep(0, range(p), None, shared_records, rows, shared=True, kept_from=kept_from)
        stores = shared_count = shared_rows = shared_grads = None
        if shared_stored is not None:
            stores = [
                [*state.packed_kv, None if state.key_bias is None
                 else state.key_bias[mask_slots(state.validity, state.packed_kv[0].size(0))]]
                for state in shared_stored
            ]
            shared_count = [store[0].size(0) for store in stores]
            shared_rows = [packed_rows(record.validity).int() for record in shared_records[p]]
            shared_grads = exact_carry_leaves(shared_records[p], [
                (*state.packed_kv, state.key_bias) for state in shared_stored])[1]
        shared_stored = None
        sums = store_sums() if contract_check and p > 0 else None

        def length(k):
            """Chunk k's tokens: the room its keys and values take behind its carry's (exact_carry_leaves)."""
            return spans[k][1] - spans[k][0]

        def prompt_rows(layer):
            """The stores' rows that hold the prompt's tokens (the first ones)."""
            return 0 if shared_count is None else shared_count[layer]

        def shared_carry():
            """The carry entering chunk p: its keys and values in the stores (flat, not copied),
            its key-side keep logits per slot."""
            out = []
            for layer, (record, (keys, values, key_bias)) in enumerate(zip(shared_records[p], stores)):
                if key_bias is not None:
                    key_bias = key_bias.new_zeros(record.validity.shape).masked_scatter_(
                        record.validity, key_bias[: shared_count[layer]])
                out.append((keys[: shared_count[layer]], values[: shared_count[layer]], key_bias))
            return out

        def hold(pieces, room):
            """The stores with a row's own tokens (pieces: per layer its (keys, values, key-side
            keep logits) boundary by boundary) behind the prompt's and at least ``room`` free rows
            behind those. A store too small is replaced, layer by layer, the prompt's rows copied."""
            nonlocal stores
            if stores is None:
                stores = [None] * len(pieces)
            for layer, store in enumerate(stores):
                parts = [] if pieces is None else pieces[layer]
                first, like = prompt_rows(layer), store if store is not None else parts[0]
                need = first + sum(part[0].size(0) for part in parts) + room
                if store is None or store[0].size(0) < need:
                    grown = [like[j].new_empty((need, like[j].size(1))) for j in range(2)]
                    for j in range(2 if first else 0):
                        grown[j][:first] = store[j][:first]
                    stores[layer] = store = [*grown, None if store is None else store[2]]
                at = first
                for part in parts:
                    store[0][at : at + part[0].size(0)], store[1][at : at + part[1].size(0)] = part[0], part[1]
                    at += part[0].size(0)
                if like[2] is not None and (first or parts):
                    store[2] = torch.cat(([store[2][:first]] if first else []) + [part[2] for part in parts])
                if pieces is not None:
                    pieces[layer] = None

        ever_carried = []
        for i in range(rows - 1, -1, -1):
            r, end = order[i], ends[i]
            records = ExactCarryRecords(shared_records)
            # the row's tokens that cross a boundary: their keys, values and key-side keep
            # logits stored once, in order; every slot of a row carry b maps to its token's
            # row (origins[b], int32: the prompt's tokens below n_shared, the row's from it)
            origins = {p: shared_rows} if p > 0 else {}
            # per row carry and layer, on the device: its slots routed to the prompt's accumulators and to
            # the row's own (split), read by the host once the row's sweep has run
            routed = {}
            pieces = None

            def split(origin, layer):
                """(shared rows, own rows) of a row carry's slots."""
                bound = prompt_rows(layer)
                none = torch.full_like(origin, -1)
                return torch.where((origin >= 0) & (origin < bound), origin, none), torch.where(origin >= bound, origin - bound, none)

            def capture(k, carried_states):
                nonlocal pieces
                layers = []
                for layer, (record, state) in enumerate(zip(records[k + 1], carried_states)):
                    source = kept_source_slots(record.keep, record.validity.size(2))
                    entering = record.dropped.size(2)
                    new = record.validity & (source >= entering)
                    base = prompt_rows(layer) + (
                        0 if pieces is None else sum(piece[0].size(0) for piece in pieces[layer]))
                    new_rows = base + new.flatten().long().cumsum(0).view_as(new) - 1
                    kept = record.validity & (source < entering)
                    previous = origins[k][layer] if k in origins else torch.full_like(source, -1)
                    from_entering = previous.gather(2, source.clamp(max=max(entering - 1, 0))) if entering else previous
                    origin = torch.where(new, new_rows, torch.where(kept, from_entering, torch.full_like(new_rows, -1)))
                    layers.append(origin.int())
                    slots = mask_slots(new, record.counts[1])
                    taken = packed_rows(state.validity)[slots]
                    piece = (state.packed_kv[0][taken], state.packed_kv[1][taken],
                             None if state.key_bias is None else state.key_bias[slots])
                    if pieces is None:
                        pieces = [[] for _ in carried_states]
                    pieces[layer].append(piece)
                origins[k + 1] = layers
                routed[k + 1] = torch.stack([torch.stack([(part >= 0).sum() for part in split(origin, layer)])
                                             for layer, origin in enumerate(layers)])

            def start():
                """The carry entering chunk p: the store's keys and values, read where they are."""
                return [CarriedLayerState(
                    keys=kv_placeholder(record.validity, keys), values=kv_placeholder(record.validity, values),
                    packed_kv=(keys, values), validity=record.validity, orig_pos=record.orig_pos.long(),
                    log_retention=record.log_retention, log_retention_prev=record.log_retention_prev,
                    key_bias=key_bias, eval_log_retention=record.eval_log_retention,
                    eval_log_retention_prev=record.eval_log_retention_prev,
                ) for record, (keys, values, key_bias) in zip(shared_records[p], shared_carry())]

            sweep(r, range(p, end), start() if p > 0 and end > p else None, records, 1, capture=capture)
            # the row's own tokens enter the stores, with accumulators of their own (the prompt's
            # tokens add to the shared ones)
            own_grads = None
            if pieces is not None:
                own_grads = [tuple(
                    parts[0][j].new_zeros((sum(part[j].size(0) for part in parts), parts[0][j].size(1)), dtype=torch.float32)
                    for j in range(2)) for parts in pieces]
            if end > 0:
                heads = records[max(p, 1)][0].validity[..., 0].numel()
                hold(pieces, heads * max(length(k) for k in range(max(p, 1), end + 1)))
            pieces = None
            if end > 0:
                # the row's share of valid tokens that crossed a boundary (mean over layers and kv heads)
                ever_carried.append((records.ever_carried(end) / max(lengths[r], 1)).mean())
            route_counts = dict(zip(routed, torch.stack(list(routed.values())).tolist())) if routed else {}

            # the row's reverse pass, its chunks last to first; chunk p reads the shared carry
            grads = None
            for k in range(end, p - 1, -1):
                next_grads, grads, carried = grads, None, None
                if k > 0:
                    # the carry is read in the stores, each slot at its token's row; nothing is copied
                    if k == p:
                        carried, grads = exact_carry_leaves(shared_records[p], [
                            exact_carry_stored(*store, record, slots)
                            for record, store, slots in zip(shared_records[p], stores, shared_rows)
                        ], shared_grads)
                    else:
                        kv, routes = [], []
                        for layer, (record, origin) in enumerate(zip(records[k], origins[k])):
                            (shared_part, own_part), (to_shared, to_own) = split(origin, layer), route_counts[k][layer]
                            kv.append(exact_carry_stored(*stores[layer], record, origin))
                            routes.append(([] if shared_grads is None else [
                                (shared_grads[layer].keys, shared_grads[layer].values, shared_part, to_shared)]) + [
                                (own_grads[layer][0], own_grads[layer][1], own_part, to_own)])
                        carried, grads = exact_carry_leaves(records[k], kv, kv_routes=routes)
                        kv = routes = None
                kept_new = None
                if k < end:
                    # the next carry's accumulators: its retention pair and key-side keep logit per
                    # slot, the keys and values of the tokens it took from chunk k from the row's own
                    compact = []
                    for layer, (record, grad, origin) in enumerate(zip(records[k + 1], next_grads, origins[k + 1])):
                        source = kept_source_slots(record.keep, record.validity.size(2))
                        new = record.validity & (source >= record.dropped.size(2))
                        own = split(origin, layer)[1][mask_slots(new, record.counts[1])]
                        compact.append(dataclasses.replace(grad, keys=own_grads[layer][0][own], values=own_grads[layer][1][own],
                                                           rows=None, new_slots=new))
                    next_grads = compact
                    if contract_check:
                        kept_new = kept_new_of(records[k + 1], stores, origins[k + 1])
                out, injection = reverse(
                    r, k, carried, last_gate(r) if merged and k == end else gate_of(r),
                    records[k + 1] if k < end else None, next_grads, kept_new,
                )
                carried = None
                pending = account(out, r, scale, 1) * (scale / accum)
                if injection is not None:
                    pending = pending + injection
                backward(pending, last=p == 0 and i == 0 and k == p)
                totals.last_output = _logged_output(out)
                out = pending = injection = None
            records = origins = own_grads = grads = next_grads = None
        totals.hinge_value = hinge_weight * torch.relu(eval_reads - target_reads).mean()
        prefix_gate = ((eval_reads > target_reads).float() * to_row).mean().reshape(1)
        # the shared prefix's reverse pass from the rows' summed accumulators
        grads, produced = shared_grads, (shared_carry() if p > 0 else None)
        sums_after = store_sums() if contract_check and p > 0 else None
        stores = shared_rows = None
        for k in range(p - 1, -1, -1):
            if k < kept_from and (k + 1) % every == 0:
                # a segment whose records the first sweep let go: swept again from the carry kept
                # at its first boundary (the same forwards: the same records, with the dropped
                # tokens' keys and values); the carry it ends on is the one ``produced`` holds
                first = k + 1 - every
                shared_records.release(k + 1)
                start = None
                if first > 0:
                    start, shared_records[first] = snapshots.pop(first)
                sweep(0, range(first, k + 1), start, shared_records, None, shared=True)
                start = None
            next_grads, grads, carried = grads, None, None
            produced_next = list(produced) if contract_check else None
            if k > 0:
                # layer by layer: a layer's rebuilt carry replaces the one it was rebuilt from
                for layer, record in enumerate(shared_records[k + 1]):
                    produced[layer] = exact_carry_rebuild(record, produced[layer], length(k))
                carried, grads = exact_carry_leaves(shared_records[k], produced,
                                                    following=(shared_records[k + 1], next_grads))
            kept_new = None if produced_next is None else [
                exact_carry_kept_new(rec, prod, rec.dropped.size(2))
                for rec, prod in zip(shared_records[k + 1], produced_next)
            ]
            produced_next = None
            out, injection = reverse(0, k, carried, prefix_gate, shared_records.pop(k + 1), next_grads, kept_new,
                                     shared=True)
            carried = None
            if contract_check and k == 0:
                read_chunk_zero(sums, sums_after)
            # a shared chunk's loss stands for every row's (its gate is the rows' mean)
            pending = account(out, None, 1.0, rows) * (1.0 / accum) + injection
            backward(pending, last=k == 0)
            totals.last_output = _logged_output(out)
            out = pending = injection = None
        if ever_carried:
            totals.ever_carried = torch.stack(ever_carried).mean()
            self.trainer_state.update_ever_carried_max(float(torch.stack(ever_carried).max()))
        return totals

    def _tree_group_step(
        self, model, inputs, input_ids, attention_mask, chunk_size, num_chunks, contract_check, kv_mismatch, kv_max_abs
    ):
        """The dense arm's shared-prompt group unchunked (tree_token_budget): the
        rows' completions in order, packed after the prompt into trees of at most
        the budget's tokens (ChunkedExtendModel._tree_forward), each tree one
        forward and one backward; every rank runs the same number of trees (a
        rank's largest tree split). The gradient is the dense group step's: each
        row's loss divided by the group size."""
        from types import SimpleNamespace

        config = self.chunked_training_config
        rows = input_ids.size(0)
        assert rows == config.shared_prompt_groups, ("rows per micro-batch", rows, config.shared_prompt_groups)
        distill = inputs.get("distill_mask")
        assert distill is not None and bool(distill.any(dim=1).all()), "a tree needs a supervised completion per row"
        starts = distill.int().argmax(dim=1)
        prompt = int(starts.min())
        if config.shared_prompt_prefix:
            # rows that share only the start of their prompts: the common prefix once, each row's own rest after it
            same = (input_ids[:, :prompt] == input_ids[:1, :prompt]).all(dim=0)
            prompt = int(same.int().cumprod(0).sum())
            assert prompt > 0, "the rows of a group must share the start of their prompts"
        else:
            assert prompt > 0 and bool((starts == prompt).all()), ("completion starts of one group", starts.tolist())
            assert bool((input_ids[:, :prompt] == input_ids[:1, :prompt]).all()), "the rows of a group must share their prompt"
        lengths = [int(n) for n in attention_mask.sum(dim=1).tolist()]
        trees = []
        for r in range(rows):
            assert bool(attention_mask[r, : lengths[r]].all()), "a tree needs right-padded rows"
            assert lengths[r] <= config.tree_token_budget, ("a row longer than the tree budget", lengths[r])
            if trees and prompt + sum(lengths[q] - prompt for q in trees[-1]) + lengths[r] - prompt <= config.tree_token_budget:
                trees[-1].append(r)
            else:
                trees.append([r])
        count = torch.tensor(len(trees), device=input_ids.device)
        if dist.is_initialized():
            dist.all_reduce(count, op=dist.ReduceOp.MAX)
        while len(trees) < int(count):
            i = max(range(len(trees)), key=lambda t: len(trees[t]))
            assert len(trees[i]) > 1, ("more trees than rows", int(count), rows)
            tree = trees.pop(i)
            trees[i:i] = [tree[: len(tree) // 2], tree[len(tree) // 2 :]]
        scale = 1.0 / rows
        accum = self.current_gradient_accumulation_steps
        dense = compute_masked_dense_causal_interactions(attention_mask).sum().float()
        total_loss = input_ids.new_zeros((), dtype=torch.float32)
        totals = SimpleNamespace(
            total_loss=total_loss, total_lm_loss=total_loss.clone(), total_row_lm_loss=total_loss.new_zeros(rows),
            total_dense=dense, total_active=dense.clone(), interaction_normalizer=int(dense),
            total_entropy_sum=total_loss.clone(), total_entropy_tokens=total_loss.clone(),
            total_pg={name: total_loss.clone() for name in _PG_STAT_NAMES}, last_output=None,
            kv_mismatch=kv_mismatch, kv_max_abs=kv_max_abs,
        )
        backward_kwargs = {}
        if getattr(self.accelerator.distributed_type, "name", "") == "DEEPSPEED":
            backward_kwargs["scale_wrt_gas"] = False
        for i, tree in enumerate(trees):
            with self.compute_loss_context_manager(), record_function("tree_forward"):
                out = model(
                    input_ids=input_ids, attention_mask=attention_mask, sequence_input_ids=input_ids,
                    sequence_attention_mask=attention_mask, chunk_start=0, distill_mask=distill,
                    dms_sample_id=inputs.get("dms_sample_id"), ce_normalizer=inputs.get("dms_ce_normalizer"),
                    pg_old_logp=inputs.get("dms_pg_old_logp"), pg_advantage=inputs.get("dms_pg_advantage"),
                    pg_has=inputs.get("dms_pg_has"), tree={"rows": tree, "prompt": prompt},
                )
            loss = out.loss.mean() if self.args.n_gpu > 1 else out.loss
            totals.total_loss = totals.total_loss + loss.detach().float() * scale
            totals.total_lm_loss = totals.total_lm_loss + out.lm_loss.detach().float() * scale
            totals.total_row_lm_loss = totals.total_row_lm_loss + out.row_lm_loss.detach().float()
            if out.token_entropy_sum is not None:
                totals.total_entropy_sum = totals.total_entropy_sum + out.token_entropy_sum.detach().float()
                totals.total_entropy_tokens = totals.total_entropy_tokens + out.token_entropy_tokens.detach().float()
            if out.policy_gradient_stats is not None:
                for name in _PG_STAT_NAMES:
                    totals.total_pg[name] = totals.total_pg[name] + out.policy_gradient_stats[name].detach().float()
            sync = i == len(trees) - 1 or getattr(self, "sync_every_backward", False)
            with (nullcontext() if sync else self.accelerator.no_sync(model)), record_function("tree_backward"):
                self.accelerator.backward(loss * (scale / accum), **backward_kwargs)
            totals.last_output = out
            out = loss = None
        return totals

    def _get_train_sampler(self, train_dataset=None):
        config = self.chunked_training_config
        if config is not None and config.shared_prompt_groups > 0:
            # a micro-batch is one group of rows sharing a prompt: the rows stay in
            # file order (the build writes a group's rows together), the groups of
            # an optimizer step sorted by prompt length so the ranks' concurrent
            # groups match (every rank encodes the shortest concurrent prefix)
            from atom.training.length_grouping import GroupLengthSampler, dataset_supervised_starts

            if self.args.per_device_train_batch_size != config.shared_prompt_groups or self.accelerator.split_batches:
                raise ValueError("shared_prompt_groups needs per-device batch = the group size and split_batches=False")
            dataset = self.train_dataset if train_dataset is None else train_dataset
            batch = config.shared_prompt_groups * self.args.gradient_accumulation_steps * self.args.world_size
            return GroupLengthSampler(dataset_supervised_starts(dataset), config.shared_prompt_groups, batch)
        if config is None or not config.group_by_length:
            return super()._get_train_sampler(train_dataset)
        from atom.training.length_grouping import OptimizerStepLengthSampler, dataset_lengths

        if self.args.train_sampling_strategy != "random":
            raise ValueError("chunked group_by_length requires the default random sampling strategy")
        if self.args.per_device_train_batch_size != 1 or self.accelerator.split_batches:
            raise ValueError("chunked group_by_length requires per-device batch 1 and split_batches=False")
        if not self.accelerator.dataloader_config.use_seedable_sampler:
            raise ValueError("chunked group_by_length requires use_seedable_sampler=True")
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return OptimizerStepLengthSampler(
            dataset_lengths(dataset),
            self.args.world_size * self.args.gradient_accumulation_steps,
            self.args.data_seed if self.args.data_seed is not None else self.args.seed,
        )

    def create_optimizer(self, model=None) -> torch.optim.Optimizer:
        """Use explicit learning rates for every extend parameter family."""
        if self.chunked_training_config is None:
            return super().create_optimizer(model=model)
        opt_model = self.model if model is None else model
        if self.optimizer is not None:
            return self.optimizer

        decay_parameters = self.get_decay_parameter_names(opt_model)
        families: dict[str, tuple[float, list[tuple[str, torch.nn.Parameter]]]] = {
            "lora": (
                self.chunked_training_config.lora_learning_rate,
                [],
            ),
            "scorer": (
                self.chunked_training_config.scorer_learning_rate
                or self.args.learning_rate,
                [],
            ),
            "embedding": (
                self.chunked_training_config.embedding_learning_rate
                or self.args.learning_rate,
                [],
            ),
            "normalization": (
                self.chunked_training_config.normalization_learning_rate
                or self.args.learning_rate,
                [],
            ),
            "base": (self.args.learning_rate, []),  # full fine-tuning (lora_enabled false)
        }
        for name, parameter in opt_model.named_parameters():
            if not parameter.requires_grad:
                continue
            family = getattr(parameter, _EXTEND_FAMILY_ATTR, None)
            if family not in families:
                raise RuntimeError(
                    "unexpected or unclassified trainable parameter in extend "
                    f"stage: {name} (family={family!r})"
                )
            families[family][1].append((name, parameter))
        if not self.chunked_training_config.lora_enabled:
            if bool(families["base"][1]) == self.chunked_training_config.retrofit or any(
                families[f][1] for f in ("lora", "embedding", "normalization")
            ):
                raise RuntimeError("full fine-tuning: every base parameter in the base family (none under retrofit), no LoRA")
        elif not families["lora"][1]:
            raise RuntimeError("extend optimizer has no LoRA parameters")
        elif not families["embedding"][1] and self.chunked_training_config.train_embeddings:
            raise RuntimeError("extend optimizer has no embedding parameters")
        elif families["embedding"][1] and not self.chunked_training_config.train_embeddings:
            raise RuntimeError("extend optimizer found embedding parameters with train_embeddings=False")
        elif not families["normalization"][1]:
            raise RuntimeError("extend optimizer has no normalization parameters")
        if not families["scorer"][1] and self.chunked_training_config.effective_arm == "mw":
            raise RuntimeError("extend optimizer has no eviction-policy parameters")

        groups = []
        for family, (learning_rate, named_parameters) in families.items():
            for use_decay in (True, False):
                parameters = [
                    parameter
                    for name, parameter in named_parameters
                    if (name in decay_parameters) == use_decay
                ]
                if parameters:
                    groups.append(
                        {
                            "params": parameters,
                            "weight_decay": (
                                self.args.weight_decay if use_decay else 0.0
                            ),
                            "lr": learning_rate,
                            "dms_family": family,
                        }
                    )

        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args,
                opt_model,
            )
        unsupported = {"params", "model", "optimizer_dict"} & set(optimizer_kwargs)
        if unsupported:
            raise NotImplementedError(
                "chunked extend optimizer does not support optimizer-owned "
                f"parameter layouts: {sorted(unsupported)}"
            )
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        """The stock schedule, with the eviction-policy group alone warmed up
        (chunked_training.scorer_warmup_steps): its multiplier is the stock
        one times r + (1 - r) * min(1, step / N); every other group is
        unchanged."""
        scheduler = super().create_scheduler(num_training_steps, optimizer=optimizer)
        cfg = self.chunked_training_config
        if cfg is None or not cfg.scorer_warmup_steps:
            return scheduler
        if scheduler is getattr(self, "_scorer_warmup_scheduler", None):
            return scheduler  # the Trainer calls this again once the scheduler exists
        assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR), type(scheduler)
        assert scheduler.last_epoch == 0, scheduler.last_epoch
        optimizer = scheduler.optimizer
        steps, ratio = cfg.scorer_warmup_steps, cfg.scorer_warmup_initial_ratio

        def warmed(shared):
            return lambda step: shared(step) * (ratio + (1.0 - ratio) * min(1.0, step / steps))

        lambdas = [
            warmed(shared) if group.get("dms_family") == "scorer" else shared
            for shared, group in zip(scheduler.lr_lambdas, optimizer.param_groups)
        ]
        assert any(group.get("dms_family") == "scorer" for group in optimizer.param_groups), (
            "scorer_warmup_steps needs an eviction-policy optimizer group"
        )
        # a fresh LambdaLR over the same groups: initial_lr is already set, and
        # its construction applies every group's multiplier at step 0
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        self._scorer_warmup_scheduler = self.lr_scheduler
        return self.lr_scheduler

    def _clip_grad_norm(self, model):
        """Per-family gradient clipping for the extend stage (chunked_training.
        clip_per_group): every optimizer group is clipped to max_grad_norm on
        its own norm. Sharded (FSDP) gradients: each rank sums its shard's
        squared norms and the sums are all-reduced, as FSDP's own
        clip_grad_norm_ does; the scale is then identical on every rank.
        Returns the pre-clip global norm (what the Trainer logs as grad_norm)
        and records the per-family pre-clip norms for the step's logs."""
        cfg = self.chunked_training_config
        if cfg is None or not cfg.clip_per_group:
            return super()._clip_grad_norm(model)
        max_norm = float(self.args.max_grad_norm)
        device = self.args.device
        family_norms: dict[str, float] = {}
        total_sq = torch.zeros((), dtype=torch.float32, device=device)
        # the full fine-tuning family is clipped on its global norm (its decay and
        # no-decay groups together); every other group on its own
        clipped: dict = {}
        for index, group in enumerate(self.optimizer.param_groups):
            grads = [p.grad for p in group["params"] if p.grad is not None]
            local_sq = (
                torch.stack([g.detach().float().pow(2).sum() for g in grads]).sum()
                if grads
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            # every rank joins the reduction, empty shards included, or FSDP deadlocks
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)
            unit = "base" if group.get("dms_family") == "base" else index
            sq, unit_grads = clipped.get(unit, (0.0, []))
            clipped[unit] = (sq + local_sq, unit_grads + grads)
            key = f"{group.get('dms_family', 'group')}{'' if group.get('weight_decay', 0.0) else '_nodecay'}_{index}"
            family_norms[key] = float(local_sq.sqrt())
            total_sq = total_sq + local_sq
        for sq, grads in clipped.values():
            coef = torch.clamp(max_norm / (sq.sqrt() + 1e-6), max=1.0)
            for g in grads:
                g.mul_(coef.to(g.dtype))
        self._extend_family_grad_norms = family_norms
        return total_sq.sqrt()

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Run stock Trainer unchanged, or the flag-gated sequence chunk loop.

        Each chunk's normalized contribution is backpropagated immediately.
        Under FSDP1 with a low-precision policy every chunk backward and every
        micro-batch synchronizes, so the gradient accumulates in the fp32 shard
        (configure_chunked_fsdp_mixed_precision); otherwise synchronization is
        suppressed for every non-final chunk, and the outer accumulation context
        suppresses the final one on non-sync gradient-accumulation microsteps.
        Synchronizing every backward, the step's forwards run with the sharded
        gradient parked (_park_fsdp_sharded_grads).
        """
        if self.chunked_training_config is None:
            return super().training_step(
                model,
                inputs,
                num_items_in_batch=num_items_in_batch,
            )
        with _sharded_grads_parked(model, getattr(self, "sync_every_backward", False)):
            return ModifiedTrainer._chunked_training_step(self, model, inputs)

    def _chunked_training_step(self, model: torch.nn.Module, inputs: dict[str, torch.Tensor | Any]) -> torch.Tensor:
        """training_step's sequence chunk loop."""
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()
        inputs = self._prepare_inputs(inputs)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        assert input_ids.ndim == 2
        assert attention_mask.shape == input_ids.shape
        assert attention_mask.dtype == torch.bool
        seq_len = input_ids.size(1)
        chunk_size = self.chunked_training_config.chunk_size
        assert seq_len % chunk_size == 0, (
            f"sequence length {seq_len} must be divisible by chunk_size {chunk_size}"
        )
        num_chunks = seq_len // chunk_size
        assert num_chunks >= 1
        if self.chunked_training_config.trim_padding:
            valid_positions = attention_mask.any(dim=0).nonzero()
            needed = int(valid_positions.max()) + 1 if valid_positions.numel() else 1
            count = torch.tensor(-(-needed // chunk_size), device=input_ids.device)
            if dist.is_initialized():
                dist.all_reduce(count, op=dist.ReduceOp.MAX)
            num_chunks = int(count)
            seq_len = num_chunks * chunk_size
            input_ids, attention_mask = input_ids[:, :seq_len], attention_mask[:, :seq_len]
            # every per-position input follows the ids
            for key in ("distill_mask", "dms_pg_old_logp", "dms_pg_advantage", "dms_pg_has"):
                if inputs.get(key) is not None:
                    inputs[key] = inputs[key][:, :seq_len]
        if str(self.args.optim).lower() in ("lomo", "adalomo"):
            raise NotImplementedError("chunked training does not support LOMO optimizers")

        carried_states: list[CarriedLayerState] | None = None
        total_loss = input_ids.new_zeros((), dtype=torch.float32)
        total_lm_loss = total_loss.clone()
        total_dms_loss = total_loss.clone()
        total_memory_reads_loss = total_loss.clone()
        total_row_lm_loss = total_loss.new_zeros(input_ids.size(0))
        total_dense = total_loss.clone()
        total_active = total_loss.clone()
        interaction_normalizer = None
        total_boundary_selected = total_loss.clone()
        total_boundary_valid = total_loss.clone()
        last_output = None
        dms_sample_id = inputs.get("dms_sample_id")
        assert dms_sample_id is not None, (
            "chunked training requires dms_sample_id for topology-stable noise"
        )
        hinge_active = hinge_value = hinge_eval_reads = hinge_target = None
        extend_model = getattr(self, "model", model)  # the unwrapped ChunkedExtendModel
        exact = self.chunked_training_config.exact_carry_gradient
        mw_exact = exact and self.chunked_training_config.effective_arm == "mw"
        # a micro-batch of rows sharing one prompt (chunked_training.shared_prompt_groups):
        # the prefix encoded once, the completions trained from its carry
        tree = self.chunked_training_config.tree_token_budget > 0
        group_path = (exact or tree) and self.chunked_training_config.shared_prompt_groups > 0 and input_ids.size(0) > 1
        kl_teacher = None
        if self.chunked_training_config.retrofit:
            with torch.no_grad(), self.compute_loss_context_manager(), record_function("teacher"):
                kl_teacher = model(
                    input_ids=input_ids, attention_mask=attention_mask, sequence_input_ids=input_ids,
                    sequence_attention_mask=attention_mask, chunk_start=0, distill_mask=inputs.get("distill_mask"),
                    teacher=True,
                )
        if getattr(extend_model, "memory_reads_hinge", False) and not (group_path and mw_exact):
            # the memory-reads hinge is per row, max(0, reads - 1 / target_cr) with the
            # evaluation rule's reads as its value, so its gradient (the noisy reads')
            # is on or off for a whole row. Each chunk is backpropagated as soon as it
            # runs, so a no-grad pass over every chunk first gives each row's value; the
            # training pass then reproduces the same forward (deterministic noise).
            hinge_eval_reads = input_ids.new_zeros(input_ids.size(0), dtype=torch.float32)
            prepass_carry = None
            with torch.no_grad(), self.compute_loss_context_manager():
                for chunk_start in range(0, seq_len, chunk_size):
                    prepass = model(
                        input_ids=input_ids[:, chunk_start : chunk_start + chunk_size],
                        attention_mask=attention_mask[:, chunk_start : chunk_start + chunk_size],
                        sequence_input_ids=input_ids,
                        sequence_attention_mask=attention_mask,
                        distill_mask=inputs.get("distill_mask"),
                        dms_sample_id=inputs.get("dms_sample_id"),
                        chunk_start=chunk_start,
                        carried_states=prepass_carry,
                        memory_reads_prepass=True,
                    )
                    hinge_eval_reads = hinge_eval_reads + prepass.eval_memory_reads_loss.float()
                    prepass_carry = prepass.carried_states
            assert prepass_carry is None, "the final chunk must not construct carry state"
            target_frac, _target_cr = extend_model.dms_schedule(extend_model.trainer_state.step)
            target_reads = reads_law_target(1.0 - target_frac, attention_mask.sum(dim=1),
                                            self.chunked_training_config.reads_law_anchor,
                                            self.chunked_training_config.reads_law_exponent_at(extend_model.trainer_state.step))
            hinge_target = target_reads
            # relu: a row exactly at the target passes no gradient
            hinge_active = (hinge_eval_reads > target_reads).float()
            hinge_value = (
                extend_model.student_model.config.dms_memory_reads_loss_weight
                * torch.relu(hinge_eval_reads - target_reads).mean()
            )
        chunk_order = list(enumerate(range(0, seq_len, chunk_size)))
        stored_carry = carry_grads = None
        injected_until = 0
        exact_records = exact_produced = exact_grads = ever_carried = None
        keep_mismatch = kv_mismatch = kv_max_abs = kept_new = None
        # the exact carry gradient's contract, checked on the process's first
        # step: the reverse pass reproduces the sweep's keys and values; every
        # rank holds the counters (a row that fits one chunk injects nothing)
        # so the all-reduce below is collective on every rank
        contract_check = exact and not getattr(self, "_exact_contract_checked", False)
        if contract_check:
            self._exact_kv_where = []
            kv_mismatch = total_loss.new_zeros((), dtype=torch.long)
            kv_max_abs = total_loss.new_zeros(())
        first_backward_checked = False
        if exact and not group_path:
            # reverse recompute: a no-grad sweep stores the carry entering the
            # last chunk; the chunks then run last to first (chunk 0 last, with
            # the gradient synchronisation)
            assert input_ids.size(0) == 1, "exact_carry_gradient needs per-device batch 1"
            valid_tokens = int(attention_mask[0].sum())
            assert bool(attention_mask[0, :valid_tokens].all()), "exact_carry_gradient needs right-padded rows"
            exact_records, sweep = ExactCarryRecords(), None
            # the sweep runs with gradients enabled and its carry flagged like
            # the reverse pass's (same_graph_carry): the compiled retention
            # maths then trace one graph for both passes and the reverse
            # reproduces the sweep bit for bit (an inference graph rounds
            # differently; the projections run a graph per chunk shape,
            # core.compile_projections_per_shape).
            # No backward runs; a chunk's graph is
            # released before the next chunk's forward
            with torch.enable_grad(), self.compute_loss_context_manager(), record_function("chunk_sweep"):
                for sweep_idx, sweep_start in enumerate(range(0, seq_len - chunk_size, chunk_size)):
                    # the dense sweep computes the chunk loss it never reads: it
                    # takes the targets the loss function requires with the
                    # policy-gradient clip or the teacher distributions
                    sweep = model(
                        input_ids=input_ids[:, sweep_start : sweep_start + chunk_size],
                        attention_mask=attention_mask[:, sweep_start : sweep_start + chunk_size],
                        sequence_input_ids=input_ids,
                        sequence_attention_mask=attention_mask,
                        distill_mask=inputs.get("distill_mask"),
                        dms_sample_id=inputs.get("dms_sample_id"),
                        ce_normalizer=inputs.get("dms_ce_normalizer"),
                        pg_old_logp=inputs.get("dms_pg_old_logp"),
                        pg_advantage=inputs.get("dms_pg_advantage"),
                        pg_has=inputs.get("dms_pg_has"),
                        chunk_start=sweep_start,
                        carried_states=(
                            None if stored_carry is None
                            else same_graph_carry(stored_carry, dense=not mw_exact, consume=mw_exact)
                        ),
                        **({"exact_pass": "sweep"} if mw_exact else {}),
                    )
                    stored_carry = sweep.carried_states
                    if mw_exact:
                        # the mw sweep compacts as training does, records each boundary
                        # for the reverse pass and owns the boundary statistics
                        exact_records[sweep_idx + 1] = exact_carry_record(sweep.candidates, stored_carry)
                        total_boundary_selected = total_boundary_selected + sweep.boundary_selected.float()
                        total_boundary_valid = total_boundary_valid + sweep.boundary_valid.float()
                    sweep = None  # its candidates are recorded; the chunk's graph goes with it
            # the grad-enabled sweep registered FSDP's post-backward hooks on its own
            # forwards' gradient accumulators (see _reset_fsdp_post_backward_hooks):
            # clear them so the reverse pass's first forward registers them anew
            _reset_fsdp_post_backward_hooks(model)
            if mw_exact and stored_carry is not None:
                # layer by layer: a layer's carry with room for the last chunk replaces the sweep's
                exact_produced = [exact_carry_with_room(stored_carry.pop(0), chunk_size) for _ in range(len(stored_carry))]
                # the row's mean over layers and kv heads (the stored keys and values scale with it)
                ever_carried = (exact_records.ever_carried(num_chunks - 1) / max(valid_tokens, 1)).mean()
                stored_carry = None
            if stored_carry is not None:
                carry_grads = [
                    (torch.zeros_like(state.keys, dtype=torch.float32), torch.zeros_like(state.values, dtype=torch.float32))
                    for state in stored_carry
                ]
            # later valid queries read a chunk's own keys and values only for
            # chunks before the row's last valid chunk
            injected_until = (max(valid_tokens, 1) - 1) // chunk_size
            chunk_order = chunk_order[::-1]
        dms_source = inputs.get("dms_source")
        total_entropy_sum = total_loss.clone()
        total_entropy_tokens = total_loss.clone()
        total_pg = {name: total_loss.clone() for name in _PG_STAT_NAMES}
        if group_path:
            # unbound: the check harness drives the step with a namespace
            group_step = (
                ModifiedTrainer._tree_group_step if tree
                else ModifiedTrainer._exact_shared_prefix_mw if mw_exact else ModifiedTrainer._exact_shared_prefix
            )
            shared = group_step(
                self,
                model, inputs, input_ids, attention_mask, chunk_size, num_chunks, contract_check, kv_mismatch, kv_max_abs
            )
            total_loss, total_lm_loss, total_row_lm_loss = shared.total_loss, shared.total_lm_loss, shared.total_row_lm_loss
            total_dense, total_active = shared.total_dense, shared.total_active
            interaction_normalizer = shared.interaction_normalizer
            total_entropy_sum, total_entropy_tokens, total_pg = shared.total_entropy_sum, shared.total_entropy_tokens, shared.total_pg
            last_output, kv_mismatch, kv_max_abs = shared.last_output, shared.kv_mismatch, shared.kv_max_abs
            if mw_exact:
                total_boundary_selected, total_boundary_valid = shared.total_boundary_selected, shared.total_boundary_valid
                keep_mismatch, ever_carried = shared.keep_mismatch, shared.ever_carried
                hinge_eval_reads, hinge_value = shared.hinge_eval_reads, shared.hinge_value
                hinge_target = shared.hinge_target
            chunk_order = []
        for chunk_idx, chunk_start in chunk_order:
            chunk_end = chunk_start + chunk_size
            is_final_chunk = chunk_idx == num_chunks - 1
            # the gradient synchronisation rides on the last backward (the
            # sequence's final chunk, or chunk 0 in reverse recompute), or on
            # every backward (sync_every_backward)
            sync_context = (
                nullcontext()
                if (chunk_idx == 0 if exact else is_final_chunk) or getattr(self, "sync_every_backward", False)
                else self.accelerator.no_sync(model)
            )
            if mw_exact:
                # carry c + 1's accumulators (chunk c + 1's backward filled them)
                # reach carry c (kept tokens' keys and values) and chunk c's graph;
                # carry c is rebuilt from carry c + 1
                next_grads, exact_grads, carried_states = exact_grads, None, None
                # the contract check keeps, from the carry entering chunk_idx + 1, only the
                # tokens kept from this chunk (at most a chunk's keys and values), never the carry
                produced_next = exact_produced if contract_check and chunk_idx < num_chunks - 1 else None
                if chunk_idx > 0:
                    if chunk_idx < num_chunks - 1:
                        exact_produced = [
                            exact_carry_rebuild(record, produced, chunk_size)
                            for record, produced in zip(exact_records[chunk_idx + 1], exact_produced)
                        ]
                    carried_states, exact_grads = exact_carry_leaves(
                        exact_records[chunk_idx], exact_produced,
                        following=(exact_records[chunk_idx + 1], next_grads) if chunk_idx < num_chunks - 1 else None,
                    )
                if produced_next is not None:
                    kept_new = [
                        exact_carry_kept_new(record, produced, record.dropped.size(2))
                        for record, produced in zip(exact_records[chunk_idx + 1], produced_next)
                    ]
                    produced_next = None
            elif exact:
                carried_states = (
                    None if chunk_idx == 0
                    else reverse_recompute_carry(stored_carry, carry_grads, chunk_start)
                )
            with sync_context:
                # profiler ranges (no-ops without an active torch.profiler)
                # so a step profile splits per-chunk forward from backward
                with self.compute_loss_context_manager(), record_function("chunk_forward"):
                    output = model(
                        input_ids=input_ids[:, chunk_start:chunk_end],
                        attention_mask=attention_mask[:, chunk_start:chunk_end],
                        sequence_input_ids=input_ids,
                        sequence_attention_mask=attention_mask,
                        distill_mask=inputs.get("distill_mask"),
                        dms_sample_id=inputs.get("dms_sample_id"),
                        ce_normalizer=inputs.get("dms_ce_normalizer"),
                        pg_old_logp=inputs.get("dms_pg_old_logp"),
                        pg_advantage=inputs.get("dms_pg_advantage"),
                        pg_has=inputs.get("dms_pg_has"),
                        chunk_start=chunk_start,
                        carried_states=carried_states,
                        **(
                            {"memory_reads_hinge_active": hinge_active}
                            if hinge_active is not None
                            else {}
                        ),
                        **({} if kl_teacher is None else {"kl_teacher": kl_teacher}),
                        **({"exact_pass": "reverse"} if mw_exact else {"own_kv": True} if exact else {}),
                    )
                loss = output.loss
                if self.args.n_gpu > 1:
                    loss = loss.mean()
                total_loss = total_loss + loss.detach().float()
                total_lm_loss = total_lm_loss + output.lm_loss.detach().float()
                if output.token_entropy_sum is not None:
                    total_entropy_sum = total_entropy_sum + output.token_entropy_sum.detach().float()
                    total_entropy_tokens = total_entropy_tokens + output.token_entropy_tokens.detach().float()
                if output.policy_gradient_stats is not None:
                    for name in _PG_STAT_NAMES:
                        total_pg[name] = total_pg[name] + output.policy_gradient_stats[name].detach().float()
                total_dms_loss = total_dms_loss + output.dms_loss.detach().float()
                total_memory_reads_loss = (
                    total_memory_reads_loss
                    + output.memory_reads_loss.detach().float()
                )
                if dms_source is not None:
                    total_row_lm_loss = total_row_lm_loss + output.row_lm_loss.float()
                total_dense = total_dense + output.dense_interactions.detach().float()
                total_active = total_active + output.active_interactions.detach().float()
                if interaction_normalizer is None:
                    interaction_normalizer = output.interaction_normalizer
                else:
                    assert interaction_normalizer == output.interaction_normalizer
                if output.boundary_selected is not None:
                    assert output.boundary_valid is not None
                    total_boundary_selected = (
                        total_boundary_selected
                        + output.boundary_selected.detach().float()
                    )
                    total_boundary_valid = (
                        total_boundary_valid
                        + output.boundary_valid.detach().float()
                    )
                else:
                    assert output.boundary_valid is None

                backward_loss = loss / self.current_gradient_accumulation_steps
                if mw_exact and chunk_idx < num_chunks - 1:
                    assert output.candidates is not None and output.own_kv is not None, (
                        "reverse recompute needs the chunk's candidates and own keys and values"
                    )
                    if kept_new is not None:
                        differing, max_abs = exact_carry_reproduction(output.own_kv, kept_new, ModifiedTrainer._kv_where(self, f"chunk {chunk_idx}"))
                        kept_new = None
                        kv_mismatch = differing if kv_mismatch is None else kv_mismatch + differing
                        kv_max_abs = max_abs if kv_max_abs is None else torch.maximum(kv_max_abs, max_abs)
                    injection, mismatch = exact_carry_injection(
                        output.candidates, output.own_kv, exact_records.pop(chunk_idx + 1), next_grads
                    )
                    backward_loss = backward_loss + injection
                    keep_mismatch = mismatch if keep_mismatch is None else keep_mismatch + mismatch
                    # the injection holds indices and accumulators only: release the graph tensors' handles
                    output.candidates = output.own_kv = None
                elif exact and chunk_idx < injected_until:
                    assert output.own_kv is not None, "reverse recompute needs the chunk's own keys and values"
                    if contract_check:
                        differing, max_abs = dense_carry_reproduction(
                            output.own_kv, stored_carry, chunk_start, ModifiedTrainer._kv_where(self, f"chunk {chunk_idx}"))
                        kv_mismatch = differing if kv_mismatch is None else kv_mismatch + differing
                        kv_max_abs = max_abs if kv_max_abs is None else torch.maximum(kv_max_abs, max_abs)
                    backward_loss = backward_loss + reverse_recompute_injection(output.own_kv, carry_grads, chunk_start)
                backward_kwargs = {}
                if getattr(self.accelerator.distributed_type, "name", "") == "DEEPSPEED":
                    backward_kwargs["scale_wrt_gas"] = False
                with record_function("chunk_backward"):
                    self.accelerator.backward(backward_loss, **backward_kwargs)
                if contract_check and exact and not first_backward_checked:
                    # every trainable parameter with an element on this rank received this backward's
                    # gradient (under FSDP a hook that did not fire leaves the original parameters'
                    # .grad None; after a synchronized backward a parameter sharded away is empty)
                    first_backward_checked = True
                    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None and p.numel()]
                    if missing:
                        raise RuntimeError(
                            f"exact carry gradient: the first backward left {len(missing)} trainable parameters "
                            f"without a gradient (first: {missing[0]}); under FSDP this is a post-backward hook "
                            "that did not fire"
                        )
            carried_states = output.carried_states
            last_output = output
        assert last_output is not None
        assert carried_states is None, "the final chunk must not construct carry state"
        assert interaction_normalizer is not None
        if mw_exact and hinge_eval_reads is not None:
            # the training passes carry no evaluation-rule twin: the logged reads are the pre-pass's
            total_memory_reads_loss = hinge_eval_reads.mean()
        if hinge_value is not None:
            # the hinge's value (the chunks summed its gradient-carrying gated term)
            total_loss = total_lm_loss + hinge_value.float()
            total_dms_loss = hinge_value.float()
        simulated_interactions = total_active / float(interaction_normalizer)
        simulated_cr = total_dense / torch.clamp(total_active, min=1.0)
        boundary_closed_frac = torch.where(
            total_boundary_valid > 0,
            1.0 - total_boundary_selected / torch.clamp(total_boundary_valid, min=1.0),
            total_boundary_valid,
        )

        logs = {
            "loss": total_loss,
            "dms_loss": total_dms_loss,
            "dms_memory_reads_loss": total_memory_reads_loss,
            "dms_target_frac": last_output.dms_target_frac.detach().float(),
            "dms_target_cr": last_output.dms_target_cr.detach().float(),
            "dms_boundary_candidate_closed_frac": boundary_closed_frac,
            "dms_boundary_candidate_cr": 1.0
            / torch.clamp(1.0 - boundary_closed_frac, min=1e-6),
            "detached_lm_loss": total_lm_loss,
            "dms_simulated_attention_interactions": simulated_interactions,
            "dms_simulated_attention_cr": simulated_cr,
            "input_tokens": total_loss.new_tensor(seq_len),
            "positions_for_loss_calculation": last_output.target_positions.detach().float(),
            "positions_without_loss_calculation": (
                total_loss.new_tensor(input_ids.numel())
                - last_output.target_positions.detach().float()
            ),
            "eos_tokens": (input_ids == last_output.eos_token_id).sum().float(),
            "masked_tokens": (~attention_mask).sum().float(),
            # Preserve counts until ModifiedTrainer.log performs the
            # cross-worker SUM.  The public ratios above are local previews;
            # log() replaces them with ratios of globally summed counts.
            "__sum_dms_dense_interactions": total_dense,
            "__sum_dms_active_interactions": total_active,
            "__sum_dms_interaction_normalizer": total_loss.new_tensor(
                interaction_normalizer
            ),
            "__sum_dms_boundary_candidate_selected": total_boundary_selected,
            "__sum_dms_boundary_candidate_valid": total_boundary_valid,
        }
        if inputs.get("dms_pg_has") is not None:
            # the student's mean next-token entropy over the supervised
            # targets (the sharpening watch of the distillation runs)
            logs["__sum_token_entropy"] = total_entropy_sum
            logs["__sum_token_entropy_tokens"] = total_entropy_tokens
        if inputs.get("dms_pg_has") is not None:
            for name in _PG_STAT_NAMES:
                logs[f"__sum_pg_{name}"] = total_pg[name]
        if inputs.get("distill_mask") is not None:
            logs["assistant_tokens"] = inputs["distill_mask"].sum().float()
        if kl_teacher is not None:
            logs["distil_loss"] = total_lm_loss  # the retrofit's name for the KL
        if hinge_eval_reads is not None:
            # the no-grad pass's evaluation-rule reads (the hinge's value) beside the training
            # pass's (dms_memory_reads_loss): on GPU the two passes may differ in the low bits
            logs["dms_memory_reads_prepass"] = hinge_eval_reads.mean()
            # the ratio each row is held to (the reads law's at its length), mean over the rows
            logs["dms_row_target_cr"] = (1.0 / hinge_target).mean()
            # each row's evaluation-rule reads over its target's (above 1: short of its ratio), mean over the rows
            logs["dms_reads_over_target"] = (hinge_eval_reads / hinge_target).mean()
        if ever_carried is not None:
            # the share of valid tokens that crossed at least one boundary (mean over layers
            # and kv heads): the stored keys and values of the reverse recompute; log() adds
            # the step's worst row (max over micro-batches and ranks)
            logs["dms_ever_carried_frac"] = ever_carried
            self.trainer_state.update_ever_carried_max(float(ever_carried))
        if keep_mismatch is not None:
            # slots whose keep decision the reverse pass reproduced differently (0 expected)
            logs["dms_exact_keep_mismatch"] = keep_mismatch.float()
        if contract_check:
            self._exact_contract_checked = True
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(kv_mismatch, op=dist.ReduceOp.SUM)
                dist.all_reduce(kv_max_abs, op=dist.ReduceOp.MAX)
            # elements of the recomputed keys and values that differ from the sweep's (0 expected)
            logs["dms_exact_kv_mismatch"] = kv_mismatch.float()
            where, self._exact_kv_where = self._exact_kv_where, None
            if int(kv_mismatch) > 0:
                # per compared chunk (the reverse pass's order) its lowest differing layer: the
                # layer below it is the first whose output the reverse pass rounded differently
                differing = [
                    f"{label} from layer {next(i for i, n in enumerate(counts) if n)} ({sum(counts)} elements)"
                    for label, counts in ((label, [int(n) for n in counts]) for label, counts in where) if any(counts)
                ]
                raise RuntimeError(
                    "exact carry gradient: the reverse pass does not reproduce the sweep's keys and values "
                    f"({int(kv_mismatch)} elements differ, max |difference| {float(kv_max_abs):.3e}); both passes "
                    "must run one graph (same_graph_carry: the sweep under grad with the reverse's carry flags); "
                    f"{len(differing)} of {len(where)} compared chunks differ on this rank: "
                    + "; ".join(differing[-8:])
                )
        if dms_source is not None:
            # one sample per row: every source's summed row CE and row count
            # (zero when absent), divided after the global SUM in log()
            for index, name in enumerate(self.source_names):
                rows = dms_source == index
                logs[f"__sum_src_ce_{name}"] = torch.where(rows, total_row_lm_loss, 0.0).sum()
                logs[f"__sum_src_rows_{name}"] = rows.sum().float()

        log_names = list(logs)
        log_values = torch.stack(
            [logs[name].reshape(()).float() for name in log_names]
        ).to(device="cpu").tolist()
        self.trainer_state.update_logs(dict(zip(log_names, log_values)))

        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()
        return total_loss / self.current_gradient_accumulation_steps

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None):
        """Save non-PreTrainedModel wrappers as a raw pytorch_model.bin.

        transformers 5.x always writes such wrappers with
        safetensors.torch.save_file, which rejects tied tensors (a model that
        ties lm_head to embed_tokens) and produces a file models/*/extract.py does
        not read; torch.save has neither problem and matches the pre-5.x
        save_safetensors=False behaviour every extract flow expects.
        """
        if isinstance(self.model, PreTrainedModel):
            return super()._save(output_dir=output_dir, state_dict=state_dict)
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")
        if state_dict is None:
            state_dict = self.model.state_dict()
        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif (
            self.data_collator is not None
            and getattr(self.data_collator, "tokenizer", None) is not None
        ):
            # both train entry points hand the tokenizer to the collator only;
            # extract.py loads it back from the checkpoint dir
            self.data_collator.tokenizer.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Log eviction metrics, dividing count ratios only after global SUM."""
        custom_logs = dict(**self.trainer_state.logs)
        # per-source CE counters: a reduction of their own, leaving the one
        # below unchanged
        source_logs = {
            name: custom_logs.pop(name)
            for name in list(custom_logs)
            if name.startswith("__sum_src_")
        }
        names = list(custom_logs.keys())
        values = [custom_logs[key] for key in names]

        if dist.is_initialized():
            values_tensor = torch.tensor(
                values,
                dtype=torch.float64,
                device=self.accelerator.device,
            )
            dist.all_reduce(values_tensor, op=dist.ReduceOp.SUM)
            world_size = dist.get_world_size()
            values = [
                value if name.startswith("__sum_") else value / world_size
                for name, value in zip(names, values_tensor.tolist())
            ]

        reduced = dict(zip(names, values))
        # the same metrics per process: a process computing a wrong forward
        # shows here, while the mean over the processes hides it
        per_rank_names = [name for name in PER_RANK_LOG_KEYS if name in custom_logs]
        if dist.is_initialized() and dist.get_world_size() > 1 and per_rank_names:
            world_size = dist.get_world_size()
            per_rank = torch.zeros(
                world_size, len(per_rank_names), dtype=torch.float64, device=self.accelerator.device
            )
            per_rank[dist.get_rank()] = torch.tensor(
                [custom_logs[name] for name in per_rank_names], dtype=torch.float64
            )
            dist.all_reduce(per_rank, op=dist.ReduceOp.SUM)
            for rank, row in enumerate(per_rank.tolist()):
                for name, value in zip(per_rank_names, row):
                    reduced[f"rank{rank}_{name}"] = value
        dense = reduced.pop("__sum_dms_dense_interactions", None)
        active = reduced.pop("__sum_dms_active_interactions", None)
        normalizer = reduced.pop("__sum_dms_interaction_normalizer", None)
        selected = reduced.pop("__sum_dms_boundary_candidate_selected", None)
        valid = reduced.pop("__sum_dms_boundary_candidate_valid", None)
        entropy_sum = reduced.pop("__sum_token_entropy", None)
        entropy_tokens = reduced.pop("__sum_token_entropy_tokens", None)
        if entropy_sum is not None and entropy_tokens:
            reduced["token_entropy"] = entropy_sum / entropy_tokens
        pg = {name: reduced.pop(f"__sum_pg_{name}", None) for name in _PG_STAT_NAMES}
        if pg["tokens"]:
            # the clipped surrogate's health: mean sampler/trainer ratio, the
            # share of completion tokens the clip zeroed, and the mean
            # |log-prob gap| between the sampler and the training pass
            reduced["pg_ratio_mean"] = pg["ratio_sum"] / pg["tokens"]
            reduced["pg_clip_frac"] = pg["clipped"] / pg["tokens"]
            reduced["pg_logp_mismatch"] = pg["mismatch_sum"] / pg["tokens"]
        if dense is not None:
            assert active is not None and normalizer is not None
            reduced["dms_simulated_attention_interactions"] = (
                active / max(normalizer, 1.0)
            )
            reduced["dms_simulated_attention_cr"] = dense / max(active, 1.0)
        if selected is not None:
            assert valid is not None
            closed = 1.0 - selected / valid if valid > 0 else 0.0
            reduced["dms_boundary_candidate_closed_frac"] = closed
            reduced["dms_boundary_candidate_cr"] = 1.0 / max(
                1.0 - closed,
                1e-6,
            )

        ever_carried_max = getattr(self.trainer_state, "_ever_carried_max", None)
        if ever_carried_max is not None:
            maximum_tensor = torch.tensor(ever_carried_max, device=self.accelerator.device, dtype=torch.float64)
            if dist.is_initialized():
                dist.all_reduce(maximum_tensor, op=dist.ReduceOp.MAX)
            reduced["dms_ever_carried_frac_max"] = float(maximum_tensor)

        target_cr = reduced.get("dms_target_cr")
        simulated_cr = reduced.get("dms_simulated_attention_cr")
        if target_cr is not None and simulated_cr is not None:
            reduced["dms_simulated_attention_cr_to_target"] = (
                simulated_cr / max(target_cr, 1.0e-12)
            )
        if source_logs:
            source_values = torch.tensor(
                list(source_logs.values()),
                dtype=torch.float64,
                device=self.accelerator.device,
            )
            if dist.is_initialized():
                dist.all_reduce(source_values, op=dist.ReduceOp.SUM)
            source_totals = dict(zip(source_logs, source_values.tolist()))
            # a source absent from the step on every rank is not logged
            for name, rows in source_totals.items():
                if name.startswith("__sum_src_rows_") and rows > 0:
                    source = name.removeprefix("__sum_src_rows_")
                    reduced[f"ce_src_{source}"] = source_totals[f"__sum_src_ce_{source}"] / rows

        # per-family pre-clip gradient norms (clip_per_group): identical on
        # every rank (all-reduced in _clip_grad_norm), so no further reduction
        for key, value in getattr(self, "_extend_family_grad_norms", {}).items():
            reduced[f"grad_norm_{key}"] = value
        cfg = getattr(self, "chunked_training_config", None)
        if cfg is not None and cfg.scorer_warmup_steps and self.optimizer is not None:
            # the warmed policy group's own rate (the Trainer logs the first group's)
            reduced["learning_rate_scorer"] = next(
                group["lr"] for group in self.optimizer.param_groups if group.get("dms_family") == "scorer"
            )
        for key, value in reduced.items():
            logs["gl_" + key] = value

        super().log(logs=logs, start_time=start_time)


# =============================================================================
# Distillation loss computation
# =============================================================================


@torch.compile()
def distillation_loss(
    student_raw_logits: torch.Tensor,  # bfloat16 of shape batch, seq, vocab
    teacher_raw_logits: torch.Tensor,  # bfloat16 of shape batch, seq, vocab
    loss_mask: torch.Tensor,  # boolean of shape batch, seq
    vocab_chunk: int,
):
    """Compute KL divergence distillation loss between student and teacher logits (forward KL)."""
    assert student_raw_logits.ndim == 3, (
        f"student_raw_logits.ndim: {student_raw_logits.ndim} != 3 (batch, seq, vocab)"
    )
    assert teacher_raw_logits.shape == student_raw_logits.shape, (
        f"teacher_raw_logits.shape: {teacher_raw_logits.shape} != student_raw_logits.shape: {student_raw_logits.shape}"
    )
    assert loss_mask.shape == student_raw_logits.shape[:2], (
        f"loss_mask.shape: {loss_mask.shape} != student_raw_logits.shape[:2]: {student_raw_logits.shape[:2]}"
    )
    assert loss_mask.dtype == torch.bool, f"loss_mask.dtype: {loss_mask.dtype} != torch.bool"

    # log Denominator of size batch, seq
    s_lse = torch.logsumexp(student_raw_logits.float(), dim=-1)  # batch, seq
    t_lse = torch.logsumexp(teacher_raw_logits.float(), dim=-1)

    # per-token KL
    token_kl = torch.zeros_like(s_lse, dtype=torch.float32)

    vocab_size = student_raw_logits.shape[-1]
    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)

        # batch, seq, vchunk
        s_chunk = student_raw_logits[..., start:end]
        t_chunk = teacher_raw_logits[..., start:end]

        s_logp = s_chunk.float() - s_lse[:, :, None]
        t_logp = t_chunk.float() - t_lse[:, :, None]

        # Forward KL: KLD(Student, Teacher)
        token_kl = token_kl + (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)

    denom = loss_mask.sum().clamp_min(1)
    token_kl = token_kl.masked_fill(~loss_mask, 0.0)
    return token_kl.sum() / denom


@torch.compile()
def calc_lm_loss(
    student_raw_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_mask: torch.Tensor,
    span_target_mask: torch.Tensor | None = None,
):
    """Compute language modeling cross-entropy loss for the student model.

    span_target_mask (optional, boolean batch x seq over TOKENS) restricts the
    metric to targets inside the mask — the assistant-span det_lm variant of
    masked distillation. Metric only; the training loss never routes here.
    """
    assert student_raw_logits.ndim == 3, (
        f"student_raw_logits.ndim: {student_raw_logits.ndim} != 3 (batch, seq, vocab)"
    )
    assert input_ids.ndim == 2, f"input_ids.ndim: {input_ids.ndim} != 2 (batch, seq)"
    assert attention_mask.ndim == 2, f"attention_mask.ndim: {attention_mask.ndim} != 2 (batch, seq)"
    assert attention_mask.dtype == torch.bool, (
        f"attention_mask.dtype: {attention_mask.dtype} != torch.bool"
    )
    assert eos_mask.ndim == 2, f"eos_mask.ndim: {eos_mask.ndim} != 2 (batch, seq)"
    assert eos_mask.dtype == torch.bool, f"eos_mask.dtype: {eos_mask.dtype} != torch.bool"
    student_raw_logits = student_raw_logits[:, :-1, :]
    s_lse = torch.logsumexp(student_raw_logits, dim=-1)

    target_ids = input_ids[:, 1:]
    source_raw_logits = student_raw_logits.gather(dim=-1, index=target_ids[:, :, None])[:, :, 0]

    assert source_raw_logits.shape == s_lse.shape
    source_logp = source_raw_logits - s_lse

    # first do not predict from masked
    # second do not predict masked
    neg_loss_mask = torch.logical_or(~attention_mask[:, :-1], ~attention_mask[:, 1:])
    # do not predict from eos
    neg_loss_mask = torch.logical_or(neg_loss_mask, ~eos_mask[:, :-1])
    if span_target_mask is not None:
        # only targets inside the span mask count
        neg_loss_mask = torch.logical_or(neg_loss_mask, ~span_target_mask[:, 1:])
    source_logp = source_logp.masked_fill(neg_loss_mask, 0.0)

    lm_loss = -source_logp.sum() / (~neg_loss_mask).sum().clamp_min(1)

    return lm_loss


def causal_lm_transition_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_token_id: int,
    target_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Valid next-token transitions over a full sequence.

    ``target_mask`` follows completion-only convention and masks the target
    token, so reasoning tokens remain supervised whenever they are part of
    the assistant span; no rendering-time stripping occurs in this path.
    """
    assert input_ids.ndim == 2
    assert attention_mask.shape == input_ids.shape
    assert attention_mask.dtype == torch.bool
    valid = attention_mask[:, :-1] & attention_mask[:, 1:]
    valid = valid & (input_ids[:, :-1] != eos_token_id)
    if target_mask is not None:
        assert target_mask.shape == input_ids.shape
        assert target_mask.dtype == torch.bool
        valid = valid & target_mask[:, 1:]
    return valid


_PG_STAT_NAMES = ("ratio_sum", "clipped", "mismatch_sum", "tokens")


def _block_log_probs(logits, targets, temperature, mask):
    """(log q(targets) [batch, n], the entropy of q summed over ``mask``'s
    positions) of one block of logits, q = softmax(logits / temperature); the
    entropy is None without ``mask`` or when the call runs inside a backward
    (an activation checkpoint's recompute: nothing reads it there)."""
    log_q = torch.log_softmax(logits.float() / temperature, dim=-1)
    logp = log_q.gather(-1, targets[..., None].long()).squeeze(-1)
    if mask is None or torch._C._current_graph_task_id() != -1:
        return logp, None
    with torch.no_grad():
        log_q = log_q.detach()
        entropy = -(log_q.exp() * log_q).sum(-1)
        return logp, entropy.masked_fill(~mask, 0.0).sum()


def _policy_block(logits, targets, temperature, mask, checkpoint_blocks):
    """_block_log_probs; with ``checkpoint_blocks`` (and gradients on) under an
    activation checkpoint: the block's fp32 log-softmax is computed again in the
    backward instead of held from the forward (the logits it reads are held)."""
    if checkpoint_blocks and torch.is_grad_enabled():
        return checkpoint(_block_log_probs, logits, targets, temperature, mask, use_reentrant=False)
    return _block_log_probs(logits, targets, temperature, mask)


def policy_gradient_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: torch.Tensor,
    has: torch.Tensor,
    mask: torch.Tensor,
    clip: tuple[float, float],
    stats: dict | None = None,
    block: int = 2048,
    temperature: float = 1.0,
    rollout_is: tuple[float, float, float] | None = None,
    dual_clip: float | None = None,
    log_ratio_floor: torch.Tensor | None = None,
    checkpoint_blocks: bool = False,
) -> torch.Tensor:
    """Per-position clipped policy-gradient surrogate (atom.rollout_targets):
    with ``q = softmax(logits / temperature)`` the policy at the sampling
    temperature and ``r = exp(log q(target) - old_logp)`` its ratio to the
    sampler and ``A`` the row's advantage, ``-min(r A, clamp(r, 1 - low,
    1 + high) A)``, the token-level objective with asymmetric clipping and no
    reference term. ``logits`` [batch, n, vocab] predict ``targets`` [batch,
    n], the tokens the sampler produced; ``old_logp`` / ``advantage`` [batch,
    n] are their sampler log-probabilities and advantage; ``has`` marks the
    positions a rollout target exists for and must cover every position of
    ``mask`` (fail closed). With ``stats``, the masked sums of the ratio, the
    clipped-token count, the |log-prob gap| to the sampler and the token
    count accumulate under the ``_PG_STAT_NAMES`` keys, the entropy under
    ``entropy_sum`` / ``entropy_tokens`` (all detached). The logits are read
    ``block`` positions at a time (_policy_block; ``checkpoint_blocks``: each
    block's log-softmax computed again in the backward)."""
    batch, n, _vocab = logits.size()
    assert targets.shape == (batch, n) and old_logp.shape == (batch, n) and advantage.shape == (batch, n), (
        targets.shape, old_logp.shape, advantage.shape, logits.shape)
    assert has.shape == (batch, n) and mask.shape == (batch, n), (has.shape, mask.shape)
    torch._assert_async(~(mask & ~has).any(), "a supervised transition has no rollout targets")
    if rollout_is is not None:
        return _rollout_corrected_token_loss(
            logits, targets, old_logp, advantage, mask, clip, stats, block, temperature, rollout_is, dual_clip,
            log_ratio_floor, checkpoint_blocks,
        )
    assert dual_clip is None, "the dual clip belongs to the rollout-corrected surrogate"
    low, high = clip
    token_loss = logits.new_zeros((batch, n), dtype=torch.float32)
    sums = {name: logits.new_zeros((), dtype=torch.float32) for name in _PG_STAT_NAMES}
    entropy_sum = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        logp, entropy = _policy_block(logits[:, start:end], targets[:, start:end], temperature,
                                      None if stats is None else mask[:, start:end], checkpoint_blocks)
        old = old_logp[:, start:end].float()
        adv = advantage[:, start:end].float()
        ratio = torch.exp(logp - old)
        clipped = ratio.clamp(1.0 - low, 1.0 + high)
        token_loss[:, start:end] = -torch.minimum(ratio * adv, clipped * adv)
        if stats is not None:
            with torch.no_grad():
                active = mask[:, start:end]
                ratio_d = ratio.detach()
                clip_hit = ((ratio_d > 1.0 + high) & (adv > 0)) | ((ratio_d < 1.0 - low) & (adv < 0))
                sums["ratio_sum"] = sums["ratio_sum"] + ratio_d.masked_fill(~active, 0.0).sum()
                sums["clipped"] = sums["clipped"] + (clip_hit & active).sum().float()
                sums["mismatch_sum"] = sums["mismatch_sum"] + (logp.detach() - old).abs().masked_fill(~active, 0.0).sum()
                sums["tokens"] = sums["tokens"] + active.sum().float()
                entropy_sum = entropy_sum + entropy
    if stats is not None:
        for name in _PG_STAT_NAMES:
            stats[name] = stats.get(name, 0.0) + sums[name]
        stats["entropy_sum"] = stats.get("entropy_sum", 0.0) + entropy_sum
        stats["entropy_tokens"] = stats.get("entropy_tokens", 0.0) + mask.sum().float()
    return token_loss


def rollout_is_weights(
    log_ratio: torch.Tensor, lower: float, upper: float, vetoed: torch.Tensor
) -> torch.Tensor:
    """verl's token-level rollout importance weights in its "clip" mode (the
    mismatch helper of volcengine/verl 21271aab): exp(log old / sampler)
    (log-ratio clamped to +-20), zero outside [lower, upper] and on the
    ``vetoed`` rows [batch]; detached."""
    weights = torch.exp(log_ratio.detach().clamp(min=-20.0, max=20.0))
    weights = weights * ((weights >= lower) & (weights <= upper)).float()
    return weights * (~vetoed).float()[:, None]


def rollout_is_vetoed(row_min_log_ratio: torch.Tensor, veto: float) -> torch.Tensor:
    """The rows holding a token whose importance weight is below ``veto``."""
    return row_min_log_ratio < torch.full((), veto, device=row_min_log_ratio.device).log()


def _rollout_corrected_token_loss(
    logits, targets, old_logp, advantage, mask, clip, stats, block, temperature, rollout_is, dual_clip, floor,
    checkpoint_blocks=False,
):
    """policy_gradient_token_loss under verl's decoupled rollout correction for
    one update per batch: the ratio r = exp(log q - log q_old) to the
    trainer's own log-probabilities (q_old = q detached: 1 in value),
    -max(-r A, -clamp(r, 1 - low, 1 + high) A), for A < 0 at most -A c
    (``dual_clip``), times the importance weight q_old / sampler of
    rollout_is_weights; a row is vetoed by its tokens here and ``floor`` [batch]
    (the least log-ratio of its other chunks). The stats' ``clipped`` counts the
    supervised tokens of weight zero, ``row_min_log_ratio`` the rows' least
    log-ratio so far."""
    batch, n = targets.shape
    low, high = clip
    lower, upper, veto = rollout_is
    logps = []
    entropy_sum = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        logp, entropy = _policy_block(logits[:, start:end], targets[:, start:end], temperature,
                                      None if stats is None else mask[:, start:end], checkpoint_blocks)
        logps.append(logp)
        if stats is not None:
            entropy_sum = entropy_sum + entropy
    logp = torch.cat(logps, dim=1)
    old, adv = old_logp.float(), advantage.float()
    log_ratio = logp.detach() - old
    row_min = log_ratio.masked_fill(~mask, float("inf")).amin(dim=1)
    if floor is not None:
        row_min = torch.minimum(row_min, floor.to(row_min))
    weights = rollout_is_weights(log_ratio, lower, upper, rollout_is_vetoed(row_min, veto))
    ratio = torch.exp((logp - logp.detach()).clamp(min=-20.0, max=20.0))
    loss1 = torch.maximum(-adv * ratio, -adv * ratio.clamp(1.0 - low, 1.0 + high))
    loss = loss1 if dual_clip is None else torch.where(adv < 0, torch.min(-adv * dual_clip, loss1), loss1)
    if stats is not None:
        with torch.no_grad():
            sampler_ratio = torch.exp(log_ratio)
            for name, value in (
                ("ratio_sum", sampler_ratio.masked_fill(~mask, 0.0).sum()),
                ("clipped", ((weights == 0) & mask).sum().float()),
                ("mismatch_sum", log_ratio.abs().masked_fill(~mask, 0.0).sum()),
                ("tokens", mask.sum().float()),
            ):
                stats[name] = stats.get(name, 0.0) + value
            stats["entropy_sum"] = stats.get("entropy_sum", 0.0) + entropy_sum
            stats["entropy_tokens"] = stats.get("entropy_tokens", 0.0) + mask.sum().float()
            stats["row_min_log_ratio"] = row_min
    return loss * weights


def policy_gradient_statistics(stats: dict) -> dict | None:
    """The policy-gradient sums of one chunk's ``stats``, or None without them."""
    return {name: stats[name] for name in _PG_STAT_NAMES} if "tokens" in stats else None


def chunked_causal_lm_loss(
    logits: torch.Tensor,
    sequence_input_ids: torch.Tensor,
    sequence_attention_mask: torch.Tensor,
    chunk_start: int,
    eos_token_id: int,
    target_mask: torch.Tensor | None = None,
    row_normalizer: torch.Tensor | None = None,
    stats: dict | None = None,
    pg_old_logp: torch.Tensor | None = None,
    pg_advantage: torch.Tensor | None = None,
    pg_has: torch.Tensor | None = None,
    pg_clip: tuple[float, float] | None = None,
    pg_temperature: float = 1.0,
    pg_rollout_is: tuple[float, float, float] | None = None,
    pg_dual_clip: float | None = None,
    pg_log_ratio_floor: torch.Tensor | None = None,
    kl_teacher: torch.Tensor | None = None,
    lm_head: Callable[[torch.Tensor], torch.Tensor] | None = None,
    pg_checkpoint_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One chunk's globally-normalized next-token xent contribution.

    The last logit of every non-final chunk predicts the first token of the
    next chunk.  Summing the returned losses therefore includes every valid
    full-sequence transition exactly once, including chunk boundaries.
    `row_normalizer` [batch] (length-neutral CE): each row's summed loss is
    divided by it instead of by the batch's target count, then averaged over
    the rows, so every target token of a source weighs the same.
    Also returns each row's detached contribution [batch]: its summed loss
    over `row_normalizer`, or without one over the row's own target count;
    summed over the chunks, the row's CE.
    With ``pg_old_logp`` / ``pg_advantage`` / ``pg_has`` (full-sequence
    [batch, seq], indexed by TARGET position) and ``pg_clip`` the per-token
    loss is the clipped policy-gradient surrogate on the row's own tokens
    (policy_gradient_token_loss; ``pg_rollout_is`` / ``pg_dual_clip`` /
    ``pg_log_ratio_floor`` its rollout correction; ``pg_checkpoint_blocks`` its
    checkpoint_blocks).
    With ``kl_teacher`` (the teacher's final hidden states at the sequence's
    valid transitions, rows then positions in order) and ``lm_head`` the
    per-token loss is KL(student || teacher) at those transitions.
    """
    assert logits.ndim == 3
    assert (pg_old_logp is None) == (pg_clip is None), "rollout targets and policy_gradient_clip come together"
    batch, chunk_len, vocab_size = logits.size()
    assert sequence_input_ids.size(0) == batch
    seq_len = sequence_input_ids.size(1)
    chunk_end = chunk_start + chunk_len
    assert 0 <= chunk_start < chunk_end <= seq_len
    transition_mask = causal_lm_transition_mask(
        sequence_input_ids,
        sequence_attention_mask,
        eos_token_id,
        target_mask=target_mask,
    )
    full_count = transition_mask.sum().clamp_min(1)
    source_end = min(chunk_end, seq_len - 1)
    source_count = source_end - chunk_start
    if source_count == 0:
        return logits.float().sum() * 0.0, full_count, logits.new_zeros(batch, dtype=torch.float32)
    targets = sequence_input_ids[:, chunk_start + 1 : source_end + 1]
    chunk_mask = transition_mask[:, chunk_start:source_end]
    if pg_old_logp is not None:
        assert pg_advantage is not None and pg_has is not None and pg_clip is not None
        assert pg_has.shape == sequence_input_ids.shape, (pg_has.shape, sequence_input_ids.shape)
        token_loss = policy_gradient_token_loss(
            logits[:, :source_count],
            targets,
            pg_old_logp[:, chunk_start + 1 : source_end + 1],
            pg_advantage[:, chunk_start + 1 : source_end + 1],
            pg_has[:, chunk_start + 1 : source_end + 1],
            chunk_mask,
            pg_clip,
            stats,
            temperature=pg_temperature,
            rollout_is=pg_rollout_is,
            dual_clip=pg_dual_clip,
            checkpoint_blocks=pg_checkpoint_blocks,
            log_ratio_floor=pg_log_ratio_floor,
        )
    elif kl_teacher is not None:
        # the chunk's transitions' rows of the teacher: those counted before them
        first = (transition_mask.flatten().cumsum(0) - 1).view(batch, -1)[:, chunk_start:source_end][chunk_mask]
        student = torch.log_softmax(logits[:, :source_count][chunk_mask].float(), dim=-1)
        teacher = torch.log_softmax(lm_head(kl_teacher[first]).float(), dim=-1)
        # a chunk without a transition stays on the graph
        token_loss = (logits[:, :1, :1].float().sum() * 0.0).expand(batch, source_count).masked_scatter(
            chunk_mask, (student.exp() * (student - teacher)).sum(dim=-1)
        )
    else:
        token_loss = torch.nn.functional.cross_entropy(
            logits[:, :source_count].float().reshape(-1, vocab_size),
            targets.reshape(-1),
            reduction="none",
        ).reshape(batch, source_count)
    masked_loss = token_loss.masked_fill(~chunk_mask, 0.0)
    if row_normalizer is None:
        contribution = masked_loss.sum() / full_count
        row_contribution = masked_loss.detach().sum(dim=1) / transition_mask.sum(dim=1).clamp_min(1)
    else:
        row_contribution = masked_loss.sum(dim=1) / row_normalizer.to(masked_loss)
        contribution = row_contribution.sum() / batch
    return contribution, full_count, row_contribution.detach()


def _logged_output(output):
    """What the step's logs read of its last chunk's output, without the
    chunk's graph: an exact carry's leaves hold their accumulators as long
    as the graph lives."""
    from types import SimpleNamespace

    return SimpleNamespace(
        dms_target_frac=output.dms_target_frac, dms_target_cr=output.dms_target_cr,
        target_positions=output.target_positions.detach(), eos_token_id=output.eos_token_id,
    )


@dataclass
class ChunkedExtendOutput:
    """One chunk returned to :class:`ModifiedTrainer`'s sequence loop."""

    loss: torch.Tensor
    lm_loss: torch.Tensor
    dms_loss: torch.Tensor
    memory_reads_loss: torch.Tensor
    carried_states: list[CarriedLayerState] | None
    dense_interactions: torch.Tensor
    active_interactions: torch.Tensor
    interaction_normalizer: int
    boundary_closed_frac: torch.Tensor | None
    boundary_selected: torch.Tensor | None
    boundary_valid: torch.Tensor | None
    target_positions: torch.Tensor
    dms_target_frac: torch.Tensor
    dms_target_cr: torch.Tensor
    eos_token_id: int
    row_lm_loss: torch.Tensor | None = None
    token_entropy_sum: torch.Tensor | None = None
    token_entropy_tokens: torch.Tensor | None = None
    policy_gradient_stats: dict | None = None
    # reverse recompute: per layer, the chunk's own (keys, values) with graph
    own_kv: list | None = None
    # mw reverse recompute: per layer, the carry candidates with their graph
    candidates: list | None = None
    # rollout correction: each row's least log-ratio through this chunk [batch]
    pg_row_min_log_ratio: torch.Tensor | None = None


@dataclass
class ChunkedHingePrepassOutput:
    """One chunk of the memory-reads hinge's no-grad pass over a row: the
    carry for the next chunk and each row's evaluation-rule reads share."""

    carried_states: list[CarriedLayerState] | None
    eval_memory_reads_loss: torch.Tensor


@dataclass
class ChunkedExactSweepOutput:
    """One chunk of the mw reverse recompute's no-grad sweep: the compacted
    carry, the candidates it came from, and the boundary statistics the step
    logs."""

    carried_states: list[CarriedLayerState] | None
    candidates: list | None
    boundary_selected: torch.Tensor | None
    boundary_valid: torch.Tensor | None
    # each row's evaluation-rule reads share (eval_rule_forward: the hinge's value)
    eval_memory_reads_loss: torch.Tensor | None = None
    # rollout correction: each row's least log-ratio through this chunk [batch]
    pg_row_min_log_ratio: torch.Tensor | None = None


# =============================================================================
# Collation
# =============================================================================


class DistillMaskCollator(DataCollatorWithPadding):
    """DataCollatorWithPadding that also batches the optional distill_mask.

    tokenizer.pad only handles its own model input names, so the token-level
    assistant mask (emitted by DataBlend when the tokenization stage computed
    one) is popped, batched, and padded here — with False, on the tokenizer's
    padding side, so mask and input_ids stay aligned. Pass-through when the
    features carry no mask.
    """

    def __init__(self, *args, rollout_targets=None, **kwargs):
        super().__init__(*args, **kwargs)
        # atom.rollout_targets.RolloutTargets: per-row sampler log-probs and
        # advantage keyed the same way, scattered to dms_pg_old_logp /
        # dms_pg_advantage [batch, seq] and the coverage dms_pg_has
        self.rollout_targets = rollout_targets

    def __call__(self, features):
        row_ids = None
        if self.rollout_targets is not None:
            row_ids = [[int(t) for t in feature["input_ids"]] for feature in features]
        sample_ids = None
        if features and "dms_sample_id" in features[0]:
            sample_ids = [feature.pop("dms_sample_id") for feature in features]
        masks = None
        if features and "distill_mask" in features[0]:
            masks = [feature.pop("distill_mask") for feature in features]
        ce_normalizers = None
        if features and "dms_ce_normalizer" in features[0]:
            ce_normalizers = [feature.pop("dms_ce_normalizer") for feature in features]
        sources = None
        if features and "dms_source" in features[0]:
            sources = [feature.pop("dms_source") for feature in features]
        batch = super().__call__(features)
        # tokenizer.pad extends a bool mask with int zeros, so a padded row
        # comes back int64; every eviction consumer asserts a bool mask
        batch["attention_mask"] = batch["attention_mask"].to(torch.bool)
        if row_ids is not None:
            seq_len = batch["input_ids"].shape[1]
            pg_old_logp = torch.zeros((len(row_ids), seq_len), dtype=torch.float32)
            pg_advantage = torch.zeros((len(row_ids), seq_len), dtype=torch.float32)
            pg_has = torch.zeros((len(row_ids), seq_len), dtype=torch.bool)
            for i, ids in enumerate(row_ids):
                left = seq_len - len(ids) if self.tokenizer.padding_side == "left" else 0
                old_logp, advantage, has = self.rollout_targets.scatter(ids, seq_len, left_pad=left)
                pg_old_logp[i] = torch.from_numpy(old_logp)
                pg_advantage[i] = torch.from_numpy(advantage)
                pg_has[i] = torch.from_numpy(has)
            batch["dms_pg_old_logp"] = pg_old_logp
            batch["dms_pg_advantage"] = pg_advantage
            batch["dms_pg_has"] = pg_has
        if masks is not None:
            seq_len = batch["input_ids"].shape[1]
            padded = torch.zeros((len(masks), seq_len), dtype=torch.bool)
            for i, mask in enumerate(masks):
                mask = torch.as_tensor(mask, dtype=torch.bool)
                assert mask.ndim == 1 and mask.shape[0] <= seq_len, (
                    f"distill_mask length {tuple(mask.shape)} exceeds padded length {seq_len}"
                )
                if self.tokenizer.padding_side == "left":
                    padded[i, seq_len - mask.shape[0] :] = mask
                else:
                    padded[i, : mask.shape[0]] = mask
            batch["distill_mask"] = padded
        if sample_ids is not None:
            batch["dms_sample_id"] = torch.as_tensor(
                sample_ids,
                dtype=torch.long,
            )
        if ce_normalizers is not None:
            batch["dms_ce_normalizer"] = torch.as_tensor(ce_normalizers, dtype=torch.float32)
        if sources is not None:
            batch["dms_source"] = torch.as_tensor(sources, dtype=torch.long)
        return batch


# =============================================================================
# Distillation forward pass
# =============================================================================


def distillation_forward(
    student_model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    dms_schedule: Callable[[int], tuple[float, float]],
    process_index: int,
    tokenizer: PreTrainedTokenizer,
    current_step: int,
    grad_acc_step: int,
    process_vocab_using_chunk: int,
    forward_fn_kwargs_student: dict[str, Any],
    dms_simulated_memory_reads_enabled: bool = True,
    process_seq_using_chunk: int = 0,
    distill_mask: torch.Tensor | None = None,
    multi_window_noise_scheme: str = "legacy",
    **kwargs: Any,
):
    """Run the distillation forward pass: the student model is its own
    teacher (teacher mode: no eviction, no noise).

    Args:
        student_model: the student model
        input_ids: input tokens for the models
        attention_mask: boolean attention mask, true -> not masked, false -> masked
        dms_schedule: fraction_of_kv_pairs_to_evict, 1/(1-fraction_of_kv_pairs_to_evict) = dms_schedule(current_step)
        process_index: used for seeding of gate noise
        tokenizer: the tokenizer used for detecting eos tokens
        current_step: the current step of the training loop (same across gradient accumulation steps)
        grad_acc_step: the current gradient accumulation step (from 0 to gradient_accumulation_steps - 1)
        process_vocab_using_chunk: the chunk size for processing the vocabulary in distillation loss calculation
        process_seq_using_chunk: > 0 selects sequence-chunked distillation: the
            teacher pass returns hidden states only and the student computes the
            loss inside its forward via chunked_distillation_and_lm_loss, so
            full-sequence full-vocab logits are never materialized (65536 tokens
            over a 262144-token vocabulary: 32 GiB per logits tensor). Teacher logits reuse
            the shared frozen lm_head; the model's forward must accept
            dms_skip_logits / dms_distill_chunked. 0 keeps the dense path
            byte-identical.
        forward_fn_kwargs_student: additional arguments for the student and teacher forwards
        dms_simulated_memory_reads_enabled: whether to compute simulated inference attention metrics.
        distill_mask: optional boolean batch x seq mask over TOKENS marking
            assistant-produced spans (masked distillation). Narrows the
            distillation KL to positions whose NEXT token is inside the mask
            (target-side, the completion-only convention) and adds the
            span-restricted det_lm metric. It deliberately never reaches
            dms_state, the noise, or either model forward: the memory-reads /
            compression loss operates on the full sequence by design (doc KV
            is the object being compressed).
        **kwargs: additional arguments for the student and teacher forwards.

    Returns:
        dict with loss (distillation + dms) and other metrics
    """
    # here hf style mask
    # true -> not masked
    eos_mask = input_ids != tokenizer.eos_token_id
    # no prediction from attn masked and no prediction from eos
    assert attention_mask.dtype == torch.bool, (
        f"attention_mask.dtype: {attention_mask.dtype} != torch.bool"
    )
    distill_loss_mask = torch.logical_and(attention_mask, eos_mask)

    if distill_mask is not None:
        assert distill_mask.shape == input_ids.shape, (
            f"distill_mask.shape: {distill_mask.shape} != input_ids.shape: {input_ids.shape}"
        )
        assert distill_mask.dtype == torch.bool, (
            f"distill_mask.dtype: {distill_mask.dtype} != torch.bool"
        )
        # per-sequence normalization is EMERGENT at micro-batch 1: the losses
        # divide by distill_loss_mask.sum() per micro-batch, so each sequence
        # contributes its per-sequence mean with equal weight (LongAlign
        # K/(N_i*M)). At batch > 1 the denominator silently becomes the
        # micro-batch token sum and long windows get out-massed — refuse.
        assert input_ids.shape[0] == 1, (
            "masked distillation requires per_device_train_batch_size == 1 "
            "(per-sequence normalization depends on it)"
        )
        # target-side application (completion-only convention): supervise the
        # positions whose NEXT token is assistant-produced, i.e. the
        # distributions the assistant tokens were generated from — including
        # the prediction of the first answer token, excluding everything
        # after the end-of-turn marker.
        kl_target_mask = torch.zeros_like(distill_mask)
        kl_target_mask[:, :-1] = distill_mask[:, 1:]
        distill_loss_mask = torch.logical_and(distill_loss_mask, kl_target_mask)

    dms_target_frac, dms_target_cr = dms_schedule(current_step)

    dms_state = AtomTrainingStateAux(
        target_frac_to_close=dms_target_frac,
        current_step=current_step,
        grad_acc_step=grad_acc_step,
        process_index=process_index,
        noise=None,
        right_padding_size=0,
        kv_cache_shape=(
            # models where only some layers are gated (for example the
            # full-attention layers of a hybrid model) expose their count and
            # per-gated-layer KV heads here so noise is not sampled for layers
            # that never read it
            getattr(
                student_model.config,
                "dms_num_gated_layers",
                student_model.config.num_hidden_layers,
            ),
            input_ids.shape[0],
            getattr(
                student_model.config,
                "dms_decision_kv_heads",
                student_model.config.num_key_value_heads,
            ),
            input_ids.shape[1],
        ),
        dms_teacher_mode=False,
    )
    dist_obj = get_gumbel_dist(dtype=torch.bfloat16, device=input_ids.device)
    dms_state.noise = get_dms_noise(
        dist=dist_obj,
        device=input_ids.device,
        dms_state=dms_state,
    )
    if getattr(student_model.config, "dms_multi_window_enabled", False):
        if multi_window_noise_scheme == "legacy":
            dms_state.multi_window_noise = get_multi_window_dms_noise(
                dist=dist_obj,
                device=input_ids.device,
                dms_state=dms_state,
                window_size=student_model.config.dms_window_size,
            )
        elif multi_window_noise_scheme == "shared_per_key":
            dms_state.multi_window_noise = get_shared_multi_window_dms_noise(
                dms_state=dms_state,
                window_size=student_model.config.dms_window_size,
            )
        else:
            raise ValueError(
                "multi_window_noise_scheme must be 'legacy' or 'shared_per_key', "
                f"got {multi_window_noise_scheme!r}"
            )

    forward_fn_kwargs_teacher = dict(forward_fn_kwargs_student)
    if process_seq_using_chunk > 0:
        forward_fn_kwargs_teacher["dms_skip_logits"] = True

    with torch.no_grad():
        dms_state_teacher = AtomTrainingStateAux(
            target_frac_to_close=None,
            current_step=current_step,
            grad_acc_step=grad_acc_step,
            process_index=process_index,
            noise=None,
            right_padding_size=0,
            kv_cache_shape=dms_state.kv_cache_shape,
            dms_teacher_mode=True,
        )
        teacher_output = student_model(
            input_ids,
            attention_mask,
            dms_state=dms_state_teacher,
            **forward_fn_kwargs_teacher,
            **kwargs,
        )
        if process_seq_using_chunk > 0:
            teacher_hidden = teacher_output.last_hidden_state
            assert teacher_hidden is not None, (
                "dms_skip_logits teacher pass returned no last_hidden_state"
            )
        else:
            teacher_logits = teacher_output.logits
            assert teacher_logits.ndim == 3, (
                f"teacher_logits.ndim: {teacher_logits.ndim} != 3 (batch, seq, vocab)"
            )

    student_forward_kwargs = dict(forward_fn_kwargs_student)
    student_forward_kwargs["dms_simulated_memory_reads_enabled"] = (
        dms_simulated_memory_reads_enabled
    )
    if process_seq_using_chunk > 0:
        student_forward_kwargs["dms_distill_chunked"] = dict(
            teacher_hidden=teacher_hidden,
            distill_loss_mask=distill_loss_mask,
            attention_mask=attention_mask,
            eos_mask=eos_mask,
            seq_chunk=process_seq_using_chunk,
            vocab_chunk=process_vocab_using_chunk,
            span_lm_mask=distill_mask,
        )
    student_output = student_model(
        input_ids,
        attention_mask,
        dms_state=dms_state,
        **student_forward_kwargs,
        **kwargs,
    )
    dms_loss = student_output.dms_loss

    assert input_ids.ndim == 2, f"input_ids.ndim: {input_ids.ndim} != 2 (batch, seq)"
    if process_seq_using_chunk > 0:
        distil_loss = student_output.dms_distil_loss
        lm_loss_detach = student_output.dms_detached_lm_loss
        span_lm_loss_detach = getattr(student_output, "dms_detached_span_lm_loss", None)
        assert distil_loss is not None and lm_loss_detach is not None, (
            "dms_distill_chunked student pass returned no chunked losses"
        )
    else:
        student_logits = student_output.logits
        assert student_logits.ndim == 3, (
            f"student_logits.ndim: {student_logits.ndim} != 3 (batch, seq, vocab)"
        )
        distil_loss = torch.utils.checkpoint.checkpoint(
            distillation_loss,
            student_logits,
            teacher_logits,
            distill_loss_mask,
            process_vocab_using_chunk,
            use_reentrant=False,
        )
        with torch.no_grad():
            lm_loss_detach = calc_lm_loss(student_logits.detach(), input_ids, attention_mask, eos_mask)
            span_lm_loss_detach = (
                calc_lm_loss(
                    student_logits.detach(),
                    input_ids,
                    attention_mask,
                    eos_mask,
                    span_target_mask=distill_mask,
                )
                if distill_mask is not None
                else None
            )

    loss = distil_loss + dms_loss

    dms_closed_frac_detach = student_output.dms_frac_closed.detach()
    dms_memory_reads_loss = student_output.dms_memory_reads_loss
    dms_simulated_attention_interactions = (
        student_output.dms_simulated_attention_interactions
    )

    result = {
        "loss": loss,
        "dms_loss": dms_loss.detach(),
        "distil_loss": distil_loss.detach(),
        "dms_target_frac": torch.tensor(dms_target_frac, dtype=torch.float32, device=loss.device),
        "dms_closed_frac": dms_closed_frac_detach,
        "dms_target_cr": torch.tensor(dms_target_cr, dtype=torch.float32, device=loss.device),
        "dms_cr": 1 / torch.clamp(1.0 - dms_closed_frac_detach, min=1e-6),
        "input_tokens": torch.tensor(input_ids.shape[1], dtype=torch.int32, device=loss.device),
        "detached_lm_loss": lm_loss_detach,
        "positions_for_loss_calculation": distill_loss_mask.sum(),
        "positions_without_loss_calculation": (~distill_loss_mask).sum(),
        "eos_tokens": (~eos_mask).to(torch.int32).sum(),
        "masked_tokens": (~attention_mask).to(torch.int32).sum(),
    }
    if distill_mask is not None:
        result["assistant_tokens"] = distill_mask.to(torch.int32).sum()
    if span_lm_loss_detach is not None:
        result["detached_span_lm_loss"] = span_lm_loss_detach
    if dms_memory_reads_loss is not None:
        result["dms_memory_reads_loss"] = dms_memory_reads_loss.detach()
    if dms_simulated_attention_interactions is not None:
        valid_tokens = attention_mask.to(torch.float32).sum(dim=-1)
        dense_attention_interactions = (
            valid_tokens * (valid_tokens + 1.0) / 2.0
        ).mean()
        result["dms_simulated_attention_interactions"] = (
            dms_simulated_attention_interactions.detach()
        )
        result["dms_simulated_attention_cr"] = dense_attention_interactions / torch.clamp(
            dms_simulated_attention_interactions.detach(),
            min=1.0,
        )

    return result


# =============================================================================
# Chunked xent extend-stage model
# =============================================================================


class ChunkedExtendModel(torch.nn.Module):
    """Qwen extend-stage wrapper: xent + multi-window memory-read pressure."""

    def __init__(
        self,
        student_model: PreTrainedModel,
        trainer_state: AtomTrainerState,
        dms_schedule: Callable[[int], tuple[float, float]],
        tokenizer: PreTrainedTokenizer,
        chunked_training_config: ChunkedTrainingConfig,
        forward_fn_kwargs_student: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.student_model = student_model
        self.trainer_state = trainer_state
        self.dms_schedule = dms_schedule
        self.tokenizer = tokenizer
        self.chunked_training_config = chunked_training_config
        self.forward_fn_kwargs_student = dict(forward_fn_kwargs_student or {})
        if chunked_training_config.exact_carry_gradient:
            # the reverse pass reproduces the sweep bit for bit: a chunk's shapes always run the same graph,
            # and no compiled function runs eagerly in one pass and compiled in the other
            compile_projections_per_shape()
            fail_past_the_recompile_limit()

        config = student_model.config
        arm = chunked_training_config.effective_arm
        self.memory_reads_hinge = False
        if arm == "mw":
            assert getattr(config, "dms_multi_window_enabled", False), (
                "the mw extend arm requires dms_multi_window_enabled"
            )
            # the memory-reads hinge (dms_memory_reads_hinge): the evaluation rule's
            # twin rides every chunk; the trainer gates each row on its whole-row value
            self.memory_reads_hinge = bool(getattr(config, "dms_memory_reads_hinge", False))
            if self.memory_reads_hinge:
                assert config.dms_memory_reads_loss_weight > 0
        assert chunked_training_config.chunk_size % config.dms_window_size == 0, (
            chunked_training_config.chunk_size,
            config.dms_window_size,
        )
        assert arm == "mw" or not getattr(config, "dms_memory_reads_hinge", False), (
            "the chunked memory-reads hinge is a multi-window (mw arm) objective"
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sequence_input_ids: torch.Tensor,
        sequence_attention_mask: torch.Tensor,
        chunk_start: int,
        carried_states: list[CarriedLayerState] | None = None,
        distill_mask: torch.Tensor | None = None,
        dms_sample_id: torch.Tensor | list[int] | None = None,
        ce_normalizer: torch.Tensor | None = None,
        memory_reads_prepass: bool = False,
        memory_reads_hinge_active: torch.Tensor | None = None,
        eval_reads: bool = True,
        own_kv: bool = False,
        exact_pass: str | None = None,
        sweep_dropped_kv: bool = True,
        pg_old_logp: torch.Tensor | None = None,
        pg_advantage: torch.Tensor | None = None,
        pg_has: torch.Tensor | None = None,
        pg_log_ratio_floor: torch.Tensor | None = None,
        tree: dict | None = None,
        teacher: bool = False,
        kl_teacher: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ChunkedExtendOutput | ChunkedHingePrepassOutput:
        """``dms_sample_id``: the rows' sample ids, [batch] int64 or, already on
        the host, a list of ints (not read back from the device).
        ``memory_reads_prepass`` (hinge only): run the chunk without the
        language-model loss and return its carry and evaluation-rule reads.
        ``memory_reads_hinge_active`` (hinge training pass): [batch] 0/1, the
        rows whose whole-row evaluation-rule reads exceed the target, or a
        function of the chunk's own evaluation-rule reads returning it.
        ``exact_pass`` (mw exact_carry_gradient): "sweep" runs the chunk
        without the language-model loss and returns its carry, candidates and
        boundary statistics; "reverse" returns the candidates with their
        graph in place of a carry. Neither carries the evaluation rule's twin,
        except under eval_rule_forward (its attention's mask, in every pass).
        ``sweep_dropped_kv`` ("sweep"): False where the boundary's record keeps no
        keys and values of the carried tokens it drops.
        ``pg_log_ratio_floor`` [batch] (rollout correction): each row's least
        log-ratio over its other chunks; a sweep given one computes the chunk's
        logits for it. ``tree`` (tree_token_budget): one packed tree of a group,
        _tree_forward's arguments, with the group's rows as the sequence.
        ``teacher`` (retrofit): the sequence's teacher_hidden instead of a chunk;
        ``kl_teacher``: that tensor, for the chunk's KL."""
        if teacher:
            return self.teacher_hidden(sequence_input_ids, sequence_attention_mask, distill_mask)
        if tree is not None:
            return self._tree_forward(
                sequence_input_ids, sequence_attention_mask, distill_mask, ce_normalizer, pg_old_logp, pg_advantage,
                pg_has, **tree,
            )
        assert self.memory_reads_hinge or not (memory_reads_prepass or memory_reads_hinge_active is not None)
        assert not (memory_reads_prepass and memory_reads_hinge_active is not None)
        # a hinge chunk without its row gate would train the linear reads loss at the hinge weight
        assert not self.memory_reads_hinge or memory_reads_prepass or memory_reads_hinge_active is not None or (
            exact_pass == "sweep"
        ), (
            "a memory-reads hinge chunk needs memory_reads_hinge_active (ModifiedTrainer.training_step)"
        )
        config = self.student_model.config
        batch, chunk_len = input_ids.size()
        seq_len = sequence_input_ids.size(1)
        window_size = config.dms_window_size
        # a whole chunk, or (the shared-prompt group step) one cut at a window boundary
        assert chunk_len <= self.chunked_training_config.chunk_size and chunk_len % window_size == 0, chunk_len
        assert seq_len % window_size == 0
        assert seq_len >= chunk_len
        assert chunk_start % window_size == 0
        assert sequence_attention_mask.dtype == torch.bool
        assert attention_mask.dtype == torch.bool
        torch._assert_async(
            torch.all(
                attention_mask
                == sequence_attention_mask[
                    :, chunk_start : chunk_start + chunk_len
                ]
            ),
            "chunk attention mask is not the matching full-sequence slice",
        )

        target_mask = None
        if self.chunked_training_config.loss_on_assistant_only:
            assert distill_mask is not None, (
                "loss_on_assistant_only requires the data collator's distill_mask"
            )
            target_mask = distill_mask

        current_step = self.trainer_state.step
        grad_acc_step = self.trainer_state.grad_acc_step
        process_index = self.trainer_state.process_index
        dms_target_frac, dms_target_cr = self.dms_schedule(current_step)
        num_layers = config.num_hidden_layers
        kv_heads = config.num_key_value_heads
        device = input_ids.device
        assert dms_sample_id is not None, (
            "chunked extend training requires dms_sample_id from the dataset"
        )
        sample_ids = tuple(int(value) for value in (
            dms_sample_id.detach().cpu().tolist() if isinstance(dms_sample_id, torch.Tensor) else dms_sample_id))
        assert len(sample_ids) == batch, (sample_ids, batch)
        arm = self.chunked_training_config.effective_arm
        # The plain gate is frozen/unused in MW and dense arms, but
        # prepare_attention_input keeps its train-mode shape invariant.
        single_window_noise = torch.zeros(
            (num_layers, batch, kv_heads, chunk_len),
            dtype=torch.bfloat16,
            device=device,
        )
        dms_state = AtomTrainingStateAux(
            target_frac_to_close=dms_target_frac,
            current_step=current_step,
            grad_acc_step=grad_acc_step,
            process_index=process_index,
            noise=single_window_noise,
            right_padding_size=0,
            kv_cache_shape=(num_layers, batch, kv_heads, chunk_len),
            dms_teacher_mode=False,
        )
        full_dense_interactions = compute_masked_dense_causal_interactions(
            sequence_attention_mask
        )
        num_global_crossings = seq_len // window_size - 1
        # one 64-bit seed per sample row (sample id and optimizer step;
        # layer/head/position/crossing are the hash counter)
        def seed(name):
            return int.from_bytes(
                hashlib.sha256(f"{name}_step_{current_step}_multi_window".encode()).digest()[:8],
                "little",
                signed=True,
            )

        def on_device(values):
            """[batch] int64 of host ints, filled on the device (a copy from the host waits for it)."""
            return torch.stack([torch.full((), value, dtype=torch.int64, device=device) for value in values])

        row_seeds = [seed(f"sample_{sample_id}") for sample_id in sample_ids]
        prompt_seeds = prompt_lengths = None
        group = self.chunked_training_config.shared_prompt_groups
        if group > 0 and arm == "mw":
            # the keys before a row's first supervised position (its prompt) draw
            # from the seed of its group (the rows sample_id // group, consecutive
            # in the file), so the group's rows share their prompt's computation
            assert distill_mask is not None, "shared_prompt_groups needs the rows' supervised completions"
            prompt_seeds = on_device([seed(f"prompt_{sample_id // group}") for sample_id in sample_ids])
            prompt_lengths = distill_mask.int().argmax(dim=1).long()
        noise = HashNoise(
            on_device(row_seeds),
            kv_heads,
            num_global_crossings,
            shared_per_key=(
                self.chunked_training_config.multi_window_noise_scheme == "shared_per_key"
            ),
            prompt_seeds=prompt_seeds,
            prompt_lengths=prompt_lengths,
        )

        model_input = ChunkedModelInput(
            chunk_start=chunk_start,
            global_seq_len=seq_len,
            sequence_validity=sequence_attention_mask,
            full_dense_interactions=full_dense_interactions,
            carried_states=carried_states,
            epsilon=self.chunked_training_config.epsilon,
            bucket_size=self.chunked_training_config.bucket_size,
            force_dense=self.chunked_training_config.force_dense,
            noise=noise,
            attention_impl=self.chunked_training_config.attention_impl,
            compile_retention=self.chunked_training_config.compile_retention,
            carried_scorer_grad=self.chunked_training_config.carried_scorer_grad,
            eval_tau=(
                (
                    config.dms_tau
                    if config.dms_multi_window_eval_tau is None
                    else config.dms_multi_window_eval_tau
                )
                if (self.memory_reads_hinge and exact_pass is None) or self.chunked_training_config.eval_rule_forward
                else None
            ),
            memory_reads_hinge_active=memory_reads_hinge_active,
            eval_reads=eval_reads,
            own_kv=own_kv,
            exact_pass=exact_pass,
            sweep_dropped_kv=sweep_dropped_kv,
            eval_rule_forward=self.chunked_training_config.eval_rule_forward,
            layer_checkpoint=self.chunked_training_config.layer_checkpoint,
        )
        position_ids = torch.arange(
            chunk_start,
            chunk_start + chunk_len,
            dtype=torch.long,
            device=device,
        ).unsqueeze(0).expand(batch, -1)
        # a sweep's logits only for the rows' least log-ratio (the rollout correction's veto)
        sweep_log_ratio = exact_pass == "sweep" and pg_log_ratio_floor is not None
        with (
            per_layer_carried_capacity()
            if self.chunked_training_config.per_layer_capacity
            else nullcontext()
        ):
            student_output = self.student_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                dms_state=dms_state,
                dms_chunked_train=model_input,
                **({"logits_to_keep": 1} if memory_reads_prepass or (exact_pass == "sweep" and not sweep_log_ratio) else {}),
                **self.forward_fn_kwargs_student,
                **kwargs,
            )
        if memory_reads_prepass:
            assert student_output.dms_chunked_eval_memory_reads_loss is not None
            return ChunkedHingePrepassOutput(
                carried_states=student_output.dms_chunked_carry,
                eval_memory_reads_loss=student_output.dms_chunked_eval_memory_reads_loss,
            )
        if exact_pass == "sweep":
            row_min = None
            if sweep_log_ratio:
                sweep_stats: dict = {}
                with torch.no_grad():
                    self._chunk_loss(student_output.logits, sequence_input_ids, sequence_attention_mask, chunk_start,
                                     target_mask, ce_normalizer, sweep_stats, pg_old_logp, pg_advantage, pg_has,
                                     pg_log_ratio_floor)
                row_min = sweep_stats.get("row_min_log_ratio", pg_log_ratio_floor)
            return ChunkedExactSweepOutput(
                carried_states=student_output.dms_chunked_carry,
                candidates=student_output.dms_chunked_candidates,
                boundary_selected=student_output.dms_chunked_boundary_selected,
                boundary_valid=student_output.dms_chunked_boundary_valid,
                eval_memory_reads_loss=student_output.dms_chunked_eval_memory_reads_loss,
                pg_row_min_log_ratio=row_min,
            )
        loss_stats: dict = {}
        # the policy-gradient blocks' fp32 log-softmax is computed again in the chunk's backward, not held
        lm_loss, target_positions, row_lm_loss = self._chunk_loss(
            student_output.logits, sequence_input_ids, sequence_attention_mask, chunk_start, target_mask,
            ce_normalizer, loss_stats if pg_old_logp is not None else None, pg_old_logp, pg_advantage, pg_has,
            pg_log_ratio_floor, kl_teacher, checkpoint_blocks=True,
        )
        assert student_output.dms_loss is not None
        assert student_output.dms_memory_reads_loss is not None
        assert student_output.dms_chunked_dense_interactions is not None
        assert student_output.dms_chunked_active_interactions is not None
        assert student_output.dms_chunked_interaction_normalizer is not None
        # The dense arm is the matched full-carry control.  Its active-read
        # fraction is identically one and therefore has zero gradient, but
        # adding the weighted constant would shift its displayed training
        # loss against MW.  Keep the efficiency counters, remove the
        # non-objective constant from both optimization and loss logging.
        dms_loss = (
            student_output.dms_loss.new_zeros(())
            if arm == "dense"
            else student_output.dms_loss
        )
        # Preserve the raw active-read fraction as a diagnostic even though
        # its weighted constant is excluded from the dense objective; under the
        # hinge it is the evaluation rule's (the hinge's value, as the retrofit logs)
        memory_reads_loss = (
            student_output.dms_chunked_eval_memory_reads_loss.mean()
            if self.memory_reads_hinge and student_output.dms_chunked_eval_memory_reads_loss is not None
            else student_output.dms_memory_reads_loss
        )
        return ChunkedExtendOutput(
            loss=lm_loss + dms_loss,
            lm_loss=lm_loss.detach(),
            dms_loss=dms_loss.detach(),
            memory_reads_loss=memory_reads_loss.detach(),
            carried_states=student_output.dms_chunked_carry,
            dense_interactions=student_output.dms_chunked_dense_interactions,
            active_interactions=student_output.dms_chunked_active_interactions,
            interaction_normalizer=(
                student_output.dms_chunked_interaction_normalizer
            ),
            boundary_closed_frac=(
                student_output.dms_chunked_boundary_closed_frac
            ),
            boundary_selected=(
                student_output.dms_chunked_boundary_selected
            ),
            boundary_valid=student_output.dms_chunked_boundary_valid,
            target_positions=target_positions,
            dms_target_frac=torch.full((), dms_target_frac, dtype=torch.float32, device=device),
            dms_target_cr=torch.full((), dms_target_cr, dtype=torch.float32, device=device),
            eos_token_id=self.tokenizer.eos_token_id,
            row_lm_loss=row_lm_loss,
            token_entropy_sum=loss_stats.get("entropy_sum"),
            token_entropy_tokens=loss_stats.get("entropy_tokens"),
            policy_gradient_stats=policy_gradient_statistics(loss_stats),
            own_kv=student_output.dms_chunked_own_kv,
            candidates=student_output.dms_chunked_candidates,
            pg_row_min_log_ratio=loss_stats.get("row_min_log_ratio"),
        )

    def teacher_hidden(self, sequence_input_ids, sequence_attention_mask, distill_mask):
        """The retrofit's teacher: the model run dense (teacher mode, one forward
        per row over its valid tokens), its final hidden states at the valid
        transitions of the loss, [transitions, hidden], rows then positions in
        order. The frozen LM head turns them into the teacher's logits chunk by
        chunk (chunked_causal_lm_loss)."""
        config = self.student_model.config
        device = sequence_input_ids.device
        transitions = causal_lm_transition_mask(
            sequence_input_ids, sequence_attention_mask, self.tokenizer.eos_token_id, target_mask=distill_mask
        )
        hidden = []
        for r, n in enumerate(int(n) for n in sequence_attention_mask.sum(dim=1).tolist()):
            assert bool(sequence_attention_mask[r, :n].all()), "the teacher needs right-padded rows"
            block_mask = create_block_mask(
                lambda b, h, q_idx, k_idx: k_idx <= q_idx, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device,
                _compile=sequence_input_ids.is_cuda,
            )
            dms_state = AtomTrainingStateAux(
                target_frac_to_close=None, current_step=self.trainer_state.step,
                grad_acc_step=self.trainer_state.grad_acc_step, process_index=self.trainer_state.process_index,
                noise=None, right_padding_size=0,
                kv_cache_shape=(config.num_hidden_layers, 1, config.num_key_value_heads, n), dms_teacher_mode=True,
            )
            row = self.student_model.model(
                input_ids=sequence_input_ids[r : r + 1, :n], position_ids=torch.arange(n, device=device)[None],
                attention_mask={"full_attention": block_mask}, use_cache=False, dms_state=dms_state,
            ).last_hidden_state[0]
            hidden.append(row[: n - 1][transitions[r, : n - 1]])
        return torch.cat(hidden)

    def _chunk_loss(self, logits, sequence_input_ids, sequence_attention_mask, chunk_start, target_mask, ce_normalizer,
                    stats, pg_old_logp, pg_advantage, pg_has, pg_log_ratio_floor, kl_teacher=None,
                    checkpoint_blocks=False):
        config = self.chunked_training_config
        return chunked_causal_lm_loss(
            logits=logits,
            sequence_input_ids=sequence_input_ids,
            sequence_attention_mask=sequence_attention_mask,
            chunk_start=chunk_start,
            eos_token_id=self.tokenizer.eos_token_id,
            target_mask=target_mask,
            row_normalizer=ce_normalizer,
            stats=stats,
            pg_old_logp=pg_old_logp,
            pg_advantage=pg_advantage,
            pg_has=pg_has,
            pg_clip=config.policy_gradient_clip,
            pg_temperature=config.policy_gradient_temperature,
            pg_rollout_is=config.policy_gradient_rollout_is,
            pg_dual_clip=config.policy_gradient_dual_clip,
            pg_log_ratio_floor=pg_log_ratio_floor,
            kl_teacher=kl_teacher,
            lm_head=self.student_model.get_output_embeddings(),
            pg_checkpoint_blocks=checkpoint_blocks,
        )

    def _tree_forward(self, sequence_input_ids, sequence_attention_mask, distill_mask, ce_normalizer, pg_old_logp,
                      pg_advantage, pg_has, rows: list, prompt: int):
        """One packed tree of a shared-prompt group (tree_token_budget, dense):
        the prompt (its first ``prompt`` tokens) once, then the completions of
        ``rows`` (indices into the group), each at the positions it has in its
        row and attending to the prompt and to itself. Each row's loss is its
        chunked_causal_lm_loss over its completion (the prompt's last position
        predicts its first token), the LM head and loss recomputed in the
        backward; the returned loss is the rows' sum."""
        from torch.utils.checkpoint import checkpoint

        config = self.student_model.config
        device = sequence_input_ids.device
        lengths = [int(n) for n in sequence_attention_mask.sum(dim=1).tolist()]
        pieces, positions, segments, starts = [sequence_input_ids[0, :prompt]], [torch.arange(prompt)], [0] * prompt, []
        for j, r in enumerate(rows):
            starts.append(sum(p.numel() for p in pieces))
            pieces.append(sequence_input_ids[r, prompt : lengths[r]])
            positions.append(torch.arange(prompt, lengths[r]))
            segments += [j + 1] * (lengths[r] - prompt)
        packed = torch.cat(pieces)[None]
        total = packed.size(1)
        segment = torch.tensor(segments, device=device)

        def mask_mod(b, h, q_idx, k_idx):
            return (k_idx <= q_idx) & ((segment[k_idx] == 0) | (segment[k_idx] == segment[q_idx]))

        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=total, KV_LEN=total, device=device,
                                       _compile=packed.is_cuda)
        dms_state = AtomTrainingStateAux(
            target_frac_to_close=None, current_step=self.trainer_state.step, grad_acc_step=self.trainer_state.grad_acc_step,
            process_index=self.trainer_state.process_index, noise=None, right_padding_size=0,
            kv_cache_shape=(config.num_hidden_layers, 1, config.num_key_value_heads, total), dms_teacher_mode=True,
        )
        hidden = self.student_model.model(
            input_ids=packed, position_ids=torch.cat(positions).to(device)[None],
            attention_mask={"full_attention": block_mask}, use_cache=False, dms_state=dms_state,
        ).last_hidden_state[0]
        lm_head = self.student_model.get_output_embeddings()
        stats: dict = {}
        first_call = set()

        def row_loss(h, r):
            # the statistics of the first call; the backward's recompute adds none
            row_stats = None if r in first_call or pg_old_logp is None else stats
            first_call.add(r)
            return self._chunk_loss(
                lm_head(h)[None], sequence_input_ids[r : r + 1], sequence_attention_mask[r : r + 1], prompt - 1,
                distill_mask[r : r + 1], None if ce_normalizer is None else ce_normalizer[r : r + 1], row_stats,
                None if pg_old_logp is None else pg_old_logp[r : r + 1],
                None if pg_advantage is None else pg_advantage[r : r + 1],
                None if pg_has is None else pg_has[r : r + 1], None,
            )

        loss = hidden.new_zeros((), dtype=torch.float32)
        row_lm_loss = hidden.new_zeros(sequence_input_ids.size(0), dtype=torch.float32)
        target_positions = hidden.new_zeros((), dtype=torch.float32)
        for j, r in enumerate(rows):
            n = lengths[r] - prompt
            # the prompt's last position, then the completion's own positions but its last
            h = torch.cat([hidden[prompt - 1 : prompt], hidden[starts[j] : starts[j] + n - 1]])
            contribution, count, row_contribution = checkpoint(row_loss, h, r, use_reentrant=False)
            loss = loss + contribution
            row_lm_loss[r] = row_contribution.squeeze(0)
            target_positions = target_positions + count.float()
        zero = loss.new_zeros(())
        return ChunkedExtendOutput(
            loss=loss, lm_loss=loss.detach(), dms_loss=zero, memory_reads_loss=zero, carried_states=None,
            dense_interactions=zero, active_interactions=zero, interaction_normalizer=1,
            boundary_closed_frac=None, boundary_selected=None, boundary_valid=None,
            target_positions=target_positions, dms_target_frac=zero, dms_target_cr=zero + 1.0,
            eos_token_id=self.tokenizer.eos_token_id, row_lm_loss=row_lm_loss,
            token_entropy_sum=stats.get("entropy_sum"), token_entropy_tokens=stats.get("entropy_tokens"),
            policy_gradient_stats=policy_gradient_statistics(stats),
        )

    def get_parameters_to_optimize(self):
        return tuple(
            param for param in self.student_model.parameters() if param.requires_grad
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.student_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )


# =============================================================================
# Combined student model
# =============================================================================


class CombinedModel(torch.nn.Module):
    """Student model wrapper for distillation training (the student is its
    own teacher)."""

    def __init__(
        self,
        student_model: PreTrainedModel,
        trainer_state: AtomTrainerState,
        dms_schedule: Callable[[int], float],
        forward_fn: Callable,
        tokenizer: PreTrainedTokenizer,
        process_vocab_using_chunk: int,
        forward_fn_kwargs_student: dict[str, Any] | None = None,
        process_seq_using_chunk: int = 0,
        multi_window_noise_scheme: str = "legacy",
    ):
        """Initialize the combined model for distillation.

        Args:
            student_model: the student model
            trainer_state: shared trainer state object (replaces global callbacks)
            dms_schedule: a function that given current step returns the compression schedule
                (target fraction of tokens to evict and compression ratio)
            forward_fn: a function that performs the forward pass
            tokenizer: the tokenizer
            process_vocab_using_chunk: the chunk size for processing the vocabulary
            forward_fn_kwargs_student: additional arguments for the student and teacher forwards
        """
        super().__init__()
        if forward_fn_kwargs_student is None:
            forward_fn_kwargs_student = {}
        self.student_model = student_model
        self.trainer_state = trainer_state
        self.dms_schedule = dms_schedule
        self.forward_fn = forward_fn

        self.tokenizer = tokenizer
        self.process_vocab_using_chunk = process_vocab_using_chunk
        self.process_seq_using_chunk = process_seq_using_chunk
        self.multi_window_noise_scheme = multi_window_noise_scheme
        self.forward_fn_kwargs_student = forward_fn_kwargs_student

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        distill_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        """Run the distillation forward pass.

        distill_mask is a named parameter (not **kwargs) so it can never leak
        into the model forwards via kwargs, and the Trainer keeps its dataset
        column.
        """
        process_index = self.trainer_state.process_index
        current_step = self.trainer_state.step
        grad_acc_step = self.trainer_state.grad_acc_step
        dms_simulated_memory_reads_enabled = self.trainer_state.should_log_this_step
        result = self.forward_fn(
            student_model=self.student_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            dms_schedule=self.dms_schedule,
            process_index=process_index,
            tokenizer=self.tokenizer,
            current_step=current_step,
            grad_acc_step=grad_acc_step,
            process_vocab_using_chunk=self.process_vocab_using_chunk,
            process_seq_using_chunk=self.process_seq_using_chunk,
            forward_fn_kwargs_student=self.forward_fn_kwargs_student,
            dms_simulated_memory_reads_enabled=dms_simulated_memory_reads_enabled,
            distill_mask=distill_mask,
            multi_window_noise_scheme=self.multi_window_noise_scheme,
            **kwargs,
        )

        self.trainer_state.update_logs(
            {
                key: value.detach().float().mean().cpu().item()
                for key, value in result.items()
            }
        )

        return result

    def get_parameters_to_optimize(self):
        """Get the trainable parameters from the student model."""
        params_to_optimize = [
            param for param in self.student_model.parameters() if param.requires_grad
        ]
        return tuple(params_to_optimize)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing on the student model."""
        self.student_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )
