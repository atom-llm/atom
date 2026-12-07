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

"""Training entry point for Qwen3 model with eviction.

Usage:
    # First run prepares the dataset (single process):
    python -m models.qwen3.train --config configs/qwen3_4b_mw_c32768_cr4_gate.yaml --prepare-dataset-only

    # Then launch distributed training:
    accelerate launch -m models.qwen3.train --config configs/qwen3_4b_mw_c32768_cr4_gate.yaml
"""

import argparse
import functools
import json
import os
import shutil
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from atom.logging import get_logger
from atom.training.checkpoints import resolve_checkpoint
from atom.training.data import (
    ConfiguredTokenizer,
    DataBlend,
    DataBlendElement,
    configure_assistant_masking,
)
from atom.training.engine import (
    attach_extend_lora,
    ChunkedExtendModel,
    CombinedModel,
    DistillationModelArguments,
    DistillMaskCollator,
    AtomTrainerState,
    ModelArguments,
    ModifiedTrainer,
    distillation_forward,
    dms_schedule,
    get_student_model,
    get_tokenizer,
)
from atom.chunked_training import ChunkedTrainingConfig
from atom.extend_profile import profile_callbacks
from transformers import (
    PreTrainedTokenizer,
    TrainingArguments,
)

from .modeling_qwen3_atom import Qwen3ForCausalLMAtom

logger = get_logger("Train")


# =============================================================================
# Config loading
# =============================================================================


def load_config(path: str) -> dict:
    """Load a YAML configuration file."""
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, output_dir: str) -> None:
    """Save the configuration to the output directory for reproducibility."""
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Saved config to {config_path}")


# =============================================================================
# Dataset parsing
# =============================================================================


def _parse_data_blend_elements(blend_string: str) -> list[DataBlendElement]:
    """Parse data blend elements from a comma-separated string.

    Args:
        blend_string: Comma-separated string of "dataset_name:weight" pairs.

    Returns:
        List of DataBlendElement objects.
    """
    import atom.training.data as rf_datasets

    elements = []
    for entry in blend_string.split(","):
        dataset_name, weight_str = entry.split(":")
        dataset = getattr(rf_datasets, dataset_name)
        weight = float(weight_str)
        logger.info(f"Adding dataset {dataset_name} with weight {weight}")
        elements.append(DataBlendElement(dataset=dataset, weight=weight))
    return elements


def _create_train_dataset(
    data_cfg: dict,
    configured_tokenizer: ConfiguredTokenizer,
    keep_order: bool = False,
) -> Dataset:
    """Create the training dataset from data blend configuration."""
    data_blend_elements = _parse_data_blend_elements(data_cfg["blend"])

    data_blend = DataBlend(
        data_blend_elements=data_blend_elements,
        configured_tokenizer=configured_tokenizer,
        train_samples=data_cfg["train_samples"],
        concat_up_to=data_cfg["max_length"],
        one_per_window=data_cfg.get("one_per_window", False),
        length_neutral_ce=data_cfg.get("length_neutral_ce", False),
        keep_order=keep_order,
        row_length_ce=data_cfg.get("row_length_ce", False),
    )

    return Dataset.from_generator(lambda: (data_blend[i] for i in range(len(data_blend))))


# =============================================================================
# Model building
# =============================================================================


def build_combined_model(
    model_args: DistillationModelArguments,
    training_args: TrainingArguments,
    dms_cfg: dict,
    data_cfg: dict,
    tokenizer: PreTrainedTokenizer,
    trainer_state: AtomTrainerState,
    zero_out_proj_alpha: bool = True,
) -> CombinedModel:
    """Build the distillation model: the student is its own teacher."""
    dms_kwargs = {
        f"dms_{k}" if not k.startswith("dms_") else k: v
        for k, v in dms_cfg.items()
        if k not in ("initial_cr", "final_cr", "final_step")
    }

    student_model = get_student_model(
        model_args,
        zero_out_proj_alpha=zero_out_proj_alpha,
        model_constructor=Qwen3ForCausalLMAtom,
        dms_kwargs=dms_kwargs,
    )

    return CombinedModel(
        student_model=student_model,
        trainer_state=trainer_state,
        dms_schedule=functools.partial(
            dms_schedule,
            training_args=training_args,
            dms_initial_cr=dms_cfg["initial_cr"],
            dms_final_cr=dms_cfg["final_cr"],
            dms_final_step=dms_cfg.get("final_step"),
        ),
        forward_fn=distillation_forward,
        tokenizer=tokenizer,
        process_vocab_using_chunk=data_cfg.get("process_vocab_using_chunk", 4096),
        forward_fn_kwargs_student=model_args.student.forward_fn_kwargs,
        multi_window_noise_scheme=data_cfg.get(
            "multi_window_noise_scheme",
            "legacy",
        ),
    )


def build_chunked_extend_model(
    model_args: DistillationModelArguments,
    training_args: TrainingArguments,
    dms_cfg: dict,
    tokenizer: PreTrainedTokenizer,
    trainer_state: AtomTrainerState,
    chunked_training_config: ChunkedTrainingConfig,
    zero_out_proj_alpha: bool = False,
) -> ChunkedExtendModel:
    """Build the no-teacher xent extend-stage model.

    Unlike a fresh distillation run, this path preserves the multi-window
    scorer of the checkpoint it starts from; zeroing it would erase the policy the
    extend stage is meant to adapt. ``zero_out_proj_alpha``: a start written
    from a model without a policy (models.qwen3.extract --start).
    """
    if chunked_training_config.layer_checkpoint and (
        (training_args.fsdp_config or {}).get("activation_checkpointing") or training_args.gradient_checkpointing
    ):
        raise ValueError(
            "chunked_training.layer_checkpoint checkpoints inside each decoder layer: turn off the whole-layer "
            "checkpointing (hf_trainer.fsdp_config.activation_checkpointing, hf_trainer.gradient_checkpointing)"
        )
    dms_kwargs = {
        f"dms_{k}" if not k.startswith("dms_") else k: v
        for k, v in dms_cfg.items()
        if k not in ("initial_cr", "final_cr", "final_step")
    }
    student_model = get_student_model(
        model_args,
        zero_out_proj_alpha=zero_out_proj_alpha,
        model_constructor=Qwen3ForCausalLMAtom,
        dms_kwargs=dms_kwargs,
    )
    student_model = attach_extend_lora(
        student_model,
        chunked_training_config,
    )
    return ChunkedExtendModel(
        student_model=student_model,
        trainer_state=trainer_state,
        dms_schedule=functools.partial(
            dms_schedule,
            training_args=training_args,
            dms_initial_cr=dms_cfg["initial_cr"],
            dms_final_cr=dms_cfg["final_cr"],
            dms_final_step=dms_cfg.get("final_step"),
        ),
        tokenizer=tokenizer,
        chunked_training_config=chunked_training_config,
        forward_fn_kwargs_student=model_args.student.forward_fn_kwargs,
    )

# =============================================================================
# Student model extraction
# =============================================================================

AUTO_MAP_CONFIG = {
    "AutoConfig": "configuration_qwen3_atom.Qwen3ConfigAtom",
    "AutoModel": "modeling_qwen3_atom.Qwen3ModelAtom",
    "AutoModelForCausalLM": "modeling_qwen3_atom.Qwen3ForCausalLMAtom",
    "AutoModelForQuestionAnswering": "modeling_qwen3_atom.Qwen3ForQuestionAnsweringAtom",
    "AutoModelForSequenceClassification": "modeling_qwen3_atom.Qwen3ForSequenceClassificationAtom",
    "AutoModelForTokenClassification": "modeling_qwen3_atom.Qwen3ForTokenClassificationAtom",
}


def extract_student_model(
    combined_model: CombinedModel,
    tokenizer: PreTrainedTokenizer,
    save_path: str,
    keep_adapter: bool = False,
) -> None:
    """Extract the student model from a CombinedModel and save it for inference.

    The saved model includes:
    - Model weights in bfloat16
    - Config with auto_map for trust_remote_code
    - Model implementation files (config.py, model.py)
    - Tokenizer

    A PEFT student is merged (W + s B A in fp32, then rounded to bf16) unless
    ``keep_adapter``: then the base is saved with its LoRA layers removed,
    unmerged, and the adapter in its trained dtype under <save_path>/adapter,
    to be applied as the separate path the trainer computes (a merged bf16 W drops deltas below half a bf16 step).

    Note: The saved model imports from the `atom` package. Make sure `atom` is
    installed (pip install -e .) in any environment where you load this model.
    """
    student_model = combined_model.student_model
    if keep_adapter:
        if not hasattr(student_model, "merge_and_unload"):
            raise ValueError("keep_adapter: the student carries no PEFT adapter")
        logger.info("Saving the PEFT LoRA adapter unmerged")
        student_model.save_pretrained(str(Path(save_path) / "adapter"), save_embedding_layers=False)
        student_model = student_model.unload()
    elif hasattr(student_model, "merge_and_unload"):
        logger.info("Merging PEFT LoRA weights into the base model for export")
        student_model = student_model.merge_and_unload(safe_merge=True)
    logger.info(f"Extracting student model to: {save_path}")

    student_model.to(torch.bfloat16)
    student_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # Update config.json with auto_map
    config_path = Path(save_path) / "config.json"
    with open(config_path) as f:
        config = json.load(f)
    config.pop("architectures", None)
    config["auto_map"] = AUTO_MAP_CONFIG
    if config.get("dms_multi_window_gate_only"):
        # the same weights are a one-shot student: its rows run the real one-shot path
        config.update(
            dms_multi_window_enabled=False,
            dms_multi_window_gate_only=False,
            dms_multi_window_key_gate=False,
            dms_multi_window_scorer=None,
        )
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Copy model implementation files for trust_remote_code
    model_dir = Path(__file__).parent
    for src_name in ["configuration_qwen3_atom.py", "modeling_qwen3_atom.py"]:
        shutil.copy(model_dir / src_name, Path(save_path) / src_name)

    logger.info(f"Successfully saved student model to: {save_path}")


# =============================================================================
# Main entry point
# =============================================================================


def main() -> None:
    """Main entry point for the training script."""
    parser = argparse.ArgumentParser(description="Train eviction adapter for Qwen3")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--prepare-dataset-only",
        action="store_true",
        help="Only prepare the dataset, then exit (run with single process first)",
    )
    args, _unknown = parser.parse_known_args()

    cfg = load_config(args.config)

    model_cfg = cfg["model"]
    dms_cfg = cfg["dms"]
    data_cfg = cfg["data"]
    hf_trainer_cfg = cfg["hf_trainer"]
    chunked_cfg_dict = cfg.get("chunked_training")
    chunked_training_config = None
    if chunked_cfg_dict is not None and chunked_cfg_dict.get("enabled", False):
        chunked_training_config = ChunkedTrainingConfig(
            **{
                key: value
                for key, value in chunked_cfg_dict.items()
                if key != "enabled"
            }
        )
        assistant_only_data = bool(data_cfg.get("assistant_only_distill", False))
        if chunked_training_config.loss_on_assistant_only != assistant_only_data:
            raise ValueError(
                "chunked_training.loss_on_assistant_only must equal "
                "data.assistant_only_distill so an assistant mask cannot be "
                "silently generated or ignored"
            )
        if chunked_training_config.trim_padding != bool(data_cfg.get("one_per_window", False)):
            raise ValueError("chunked_training.trim_padding must equal data.one_per_window")

    stray_rope_keys = [key for key in model_cfg if "rope" in key and key != "rope_scaling"]
    if stray_rope_keys:
        raise ValueError(
            f"unrecognized rope keys in model config: {stray_rope_keys}; "
            "expected rope_scaling"
        )

    # Build model arguments
    model_args = DistillationModelArguments(
        student=ModelArguments(
            model_name_or_path=model_cfg["name"],
            dtype=model_cfg.get("dtype", "float32"),
            forward_fn_kwargs=model_cfg.get("forward_fn_kwargs", {}),
            rope_scaling=model_cfg.get("rope_scaling"),
            tokenizer_name_or_path=model_cfg.get("tokenizer_name"),
        ),
    )

    # Resolve checkpoint resume (dataset prep runs in one process and resumes nothing)
    resume_from_checkpoint = None if args.prepare_dataset_only else resolve_checkpoint(cfg)
    if resume_from_checkpoint:
        hf_trainer_cfg["resume_from_checkpoint"] = resume_from_checkpoint

    training_args = TrainingArguments(**hf_trainer_cfg)

    logger.info(f"\n--- Config ---\n{yaml.dump(cfg, default_flow_style=False)}")

    # Tokenizer
    tokenizer = get_tokenizer(model_args.student)
    tokenizer_kwargs = data_cfg.get("tokenizer_kwargs", {})
    configured_tokenizer = ConfiguredTokenizer(
        tokenizer=tokenizer,
        apply_chat_template_kwargs=tokenizer_kwargs,
        encode_kwargs={},
    )
    configure_assistant_masking(data_cfg, configured_tokenizer, hf_trainer_cfg, chunked_training_config)

    # Dataset
    if data_cfg.get("rollout_rows"):
        # the policy-gradient stage draws one iteration's rollout rows
        import atom.training.data as rf_datasets

        rf_datasets.set_rollout_rows(data_cfg["rollout_rows"])
    # the shared-prompt group step keeps a group's consecutive rows together
    keep_order = bool(chunked_training_config is not None and chunked_training_config.shared_prompt_groups > 0)
    train_dataset = _create_train_dataset(data_cfg, configured_tokenizer, keep_order=keep_order)

    if args.prepare_dataset_only:
        logger.info("Dataset preparation complete. Exiting (--prepare-dataset-only).")
        return

    # Save config for reproducibility
    save_config(cfg, training_args.output_dir)

    # Build model.  Absence of the block preserves the distillation path.
    trainer_state = AtomTrainerState()
    if chunked_training_config is not None:
        combined_model = build_chunked_extend_model(
            model_args=model_args,
            training_args=training_args,
            dms_cfg=dms_cfg,
            tokenizer=tokenizer,
            trainer_state=trainer_state,
            chunked_training_config=chunked_training_config,
        )
    else:
        combined_model = build_combined_model(
            model_args=model_args,
            training_args=training_args,
            dms_cfg=dms_cfg,
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            trainer_state=trainer_state,
            zero_out_proj_alpha=resume_from_checkpoint is None,
        )

    source_names = None
    if data_cfg.get("one_per_window", False):
        # pads after the sample: causal attention never reads them
        tokenizer.padding_side = "right"
        # one source per row: the chunked step logs the CE per source
        source_names = [entry.split(":")[0] for entry in data_cfg["blend"].split(",")]
    rollout_targets = None
    policy_gradient = chunked_training_config is not None and chunked_training_config.policy_gradient_clip is not None
    if data_cfg.get("rollout_targets"):
        # policy gradient on sampled rows: the sampler's log-probs and the
        # advantage at every completion token, keyed by the row's own tokens
        # (atom.rollout_targets; written by scripts/rl_rollout.py)
        from atom.rollout_targets import RolloutTargets

        if not policy_gradient:
            raise ValueError("data.rollout_targets needs chunked_training.policy_gradient_clip")
        if not (data_cfg.get("one_per_window") and data_cfg.get("assistant_only_distill")):
            raise ValueError("data.rollout_targets needs one_per_window and assistant_only_distill")
        rollout_targets = RolloutTargets(data_cfg["rollout_targets"])
        missing = sum(not rollout_targets.has(row["input_ids"]) for row in train_dataset)
        if missing:
            raise ValueError(f"{missing} of {len(train_dataset)} training rows have no rollout targets under {data_cfg['rollout_targets']}")
        logger.info(f"Rollout targets: {len(rollout_targets)} rows under {data_cfg['rollout_targets']}, every training row covered")
    elif policy_gradient:
        raise ValueError("chunked_training.policy_gradient_clip needs data.rollout_targets")
    data_collator = DistillMaskCollator(
        tokenizer=tokenizer,
        padding="max_length",
        max_length=data_cfg["max_length"],
        return_tensors="pt",
        rollout_targets=rollout_targets,
    )

    trainer = ModifiedTrainer(
        trainer_state=trainer_state,
        chunked_training_config=chunked_training_config,
        source_names=source_names,
        model=combined_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator,
        # empty unless experiment.profile_json is set (the extend-stage
        # calibration profile); no recipe without it is affected
        callbacks=profile_callbacks(cfg) or None,
    )

    trainer_state.set_trainer(trainer)

    # Train
    if resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        trainer.train()

    # Do not call save_pretrained() on the live model after FSDP training. That
    # can serialize flattened parameters. Export a loadable HF model from the
    # full checkpoint with models.qwen3.extract instead.
    if training_args.should_save:
        logger.info(
            "Training checkpoints saved. Export a loadable student model with "
            "`python -m models.qwen3.extract --config ... --checkpoint ...`."
        )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
