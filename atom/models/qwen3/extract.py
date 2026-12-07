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

r"""Extract a trained eviction student model from an intermediate checkpoint.

Usage:
    python -m models.qwen3.extract \
        --config configs/qwen3_4b_mw_c32768_cr4_gate.yaml \
        --checkpoint retrofit/outputs/mw-4b-cr4-gate-c32768/checkpoint-544 \
        --output /workspace/retrofit-students/dms-qwen3-4b-mw-cr4-gate-c32768-w512-s42

A LoRA (extend-stage) checkpoint is merged into bf16 weights unless
--keep_adapter, which saves the base unmerged and the adapter under
<output>/adapter, to be applied as a separate path.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from atom.logging import get_logger
from atom.training.engine import DistillationModelArguments, AtomTrainerState, ModelArguments
from atom.chunked_training import ChunkedTrainingConfig
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from .train import (
    build_chunked_extend_model,
    build_combined_model,
    extract_student_model,
    load_config,
)

logger = get_logger("Extract")


def _shard_for(save_path: Path, tensor_name: str) -> Path:
    """Locate the safetensors file holding a tensor, sharded or not."""
    single = save_path / "model.safetensors"
    if single.exists():
        return single
    index_path = save_path / "model.safetensors.index.json"
    if not index_path.exists():
        raise SystemExit(
            f"Missing model.safetensors and model.safetensors.index.json in {save_path}"
        )
    with index_path.open() as f:
        weight_map = json.load(f)["weight_map"]
    if tensor_name not in weight_map:
        raise SystemExit(f"Tensor {tensor_name} absent from the shard index in {save_path}")
    return save_path / weight_map[tensor_name]


def _get_tensor(save_path: Path, tensor_name: str):
    with safe_open(_shard_for(save_path, tensor_name), framework="pt", device="cpu") as t:
        return t.get_tensor(tensor_name)


def _validate_tensor_shapes(save_path: Path) -> None:
    config_path = save_path / "config.json"
    if not config_path.exists():
        raise SystemExit(f"Missing config.json in {save_path}")

    with config_path.open() as f:
        config = json.load(f)
    expected_embed_shape = (config["vocab_size"], config["hidden_size"])

    embed = tuple(_get_tensor(save_path, "model.embed_tokens.weight").shape)
    if embed != expected_embed_shape:
        raise SystemExit(
            "Bad saved embedding shape: "
            f"{embed} != {expected_embed_shape}. "
            "This usually means an FSDP-flattened module was saved directly."
        )

    q_proj = tuple(_get_tensor(save_path, "model.layers.0.self_attn.q_proj.weight").shape)
    if len(q_proj) != 2:
        raise SystemExit(
            "Bad saved q_proj shape: "
            f"{q_proj}. This model is not a normal HF checkpoint."
        )


def validate_saved_model(save_path: Path, load_model: bool) -> None:
    _validate_tensor_shapes(save_path)
    if not load_model:
        return

    logger.info(f"Validating loadable HF model at: {save_path}")
    model = AutoModelForCausalLM.from_pretrained(
        str(save_path),
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    del model


def atomic_extract_student_model(
    combined_model,
    tokenizer,
    save_path: Path,
    validate_load: bool,
    keep_adapter: bool = False,
) -> None:
    if save_path.exists():
        raise SystemExit(f"Output already exists, refusing to overwrite: {save_path}")

    tmp_path = save_path.with_name(f".{save_path.name}.tmp-{os.getpid()}")
    if tmp_path.exists():
        raise SystemExit(f"Temporary output already exists: {tmp_path}")

    extract_student_model(combined_model, tokenizer, str(tmp_path), keep_adapter=keep_adapter)
    validate_saved_model(tmp_path, load_model=validate_load)
    tmp_path.rename(save_path)
    logger.info(f"Atomic export complete: {save_path}")


def main() -> None:
    """Extract student model from a training checkpoint, or write a chunked config's start."""
    parser = argparse.ArgumentParser(
        description="Extract eviction student model from a training checkpoint."
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the training YAML config"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=str, help="Path to the checkpoint directory")
    source.add_argument(
        "--start",
        type=str,
        help="In place of a checkpoint: a model without an eviction policy (the base model). The output is "
        "that model under the chunked config's dms block with the policy's projections zeroed (the fixed-policy "
        "model of the training-free baselines); needs --output.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (defaults to checkpoint/student_model_hf)",
    )
    parser.add_argument(
        "--no-load-validate",
        action="store_true",
        help="Skip full AutoModelForCausalLM.from_pretrained validation.",
    )
    parser.add_argument(
        "--keep_adapter",
        action="store_true",
        help="PEFT students: save the base unmerged and the LoRA adapter under <output>/adapter "
        "(the trained values), applied as a separate path at evaluation instead of merged into bf16 weights.",
    )
    cli_args = parser.parse_args()

    cfg = load_config(cli_args.config)
    model_cfg = cfg["model"]
    dms_cfg = cfg["dms"]
    data_cfg = cfg["data"]

    chunked_cfg = cfg.get("chunked_training")
    if cli_args.start:
        if not cli_args.output or not (chunked_cfg or {}).get("enabled", False):
            raise SystemExit("--start: a chunked config's start, written to --output")
        model_cfg = {**model_cfg, "name": cli_args.start}
        model_path = None
        save_path = Path(cli_args.output)
        tokenizer = AutoTokenizer.from_pretrained(model_cfg.get("tokenizer_name") or cli_args.start)
    else:
        checkpoint_dir = Path(cli_args.checkpoint)
        model_path = checkpoint_dir / "pytorch_model.bin"
        if not model_path.exists():
            raise SystemExit(f"Missing checkpoint model file: {model_path}")
        save_path = Path(cli_args.output) if cli_args.output else checkpoint_dir / "student_model_hf"
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))

    logger.info(f"Loading model from: {model_path or cli_args.start}")
    logger.info(f"Saving model to: {save_path}")

    model_args = DistillationModelArguments(
        student=ModelArguments(
            model_name_or_path=model_cfg["name"],
            dtype=model_cfg.get("dtype", "float32"),
            forward_fn_kwargs=model_cfg.get("forward_fn_kwargs", {}),
            rope_scaling=model_cfg.get("rope_scaling"),
        ),
    )

    training_args = TrainingArguments(output_dir=".")
    trainer_state = AtomTrainerState()

    logger.info("Creating combined model...")
    if chunked_cfg is not None and chunked_cfg.get("enabled", False):
        chunked_training_config = ChunkedTrainingConfig(
            **{key: value for key, value in chunked_cfg.items() if key != "enabled"}
        )
        combined_model = build_chunked_extend_model(
            model_args=model_args,
            training_args=training_args,
            dms_cfg=dms_cfg,
            tokenizer=tokenizer,
            trainer_state=trainer_state,
            chunked_training_config=chunked_training_config,
            zero_out_proj_alpha=bool(cli_args.start),
        )
    else:
        combined_model = build_combined_model(
            model_args=model_args,
            training_args=training_args,
            dms_cfg=dms_cfg,
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            trainer_state=trainer_state,
        )

    if model_path is not None:
        logger.info("Loading checkpoint weights...")
        combined_model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )

    atomic_extract_student_model(
        combined_model=combined_model,
        tokenizer=tokenizer,
        save_path=save_path,
        validate_load=not cli_args.no_load_validate,
        keep_adapter=cli_args.keep_adapter,
    )


if __name__ == "__main__":
    main()
