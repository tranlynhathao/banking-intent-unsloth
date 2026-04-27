#!/usr/bin/env python3
"""Fine-tune an Unsloth generative intent classifier on BANKING77."""

from __future__ import annotations

import argparse
import inspect
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset


def read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def project_root_from_config(config_path: Path) -> Path:
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return Path.cwd().resolve()


def resolve_path(path_value: str, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_label_mapping(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Label mapping not found: {path}. Run scripts/preprocess_data.py first.")
    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if "labels" not in mapping:
        raise ValueError("label_mapping.json must contain a 'labels' field.")
    return mapping


def build_prompt(message: str, labels: Iterable[str]) -> str:
    allowed_labels = ", ".join(labels)
    return (
        "Instruction:\n"
        "You are an intent classification system for banking customer support.\n"
        "Classify the user message into exactly one of the allowed intent labels.\n"
        f"Allowed labels: {allowed_labels}\n\n"
        "Message:\n"
        f"{message}\n\n"
        "Answer:\n"
    )


def dataframe_to_sft_dataset(frame: pd.DataFrame, labels: List[str], eos_token: str) -> Dataset:
    required = {"text", "label", "label_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {', '.join(sorted(missing))}")

    records = []
    valid_labels = set(labels)
    for _, row in frame.iterrows():
        label = str(row["label"])
        if label not in valid_labels:
            raise ValueError(f"Unexpected label in training data: {label}")
        prompt = build_prompt(str(row["text"]), labels)
        records.append({"text": prompt + label + eos_token})

    return Dataset.from_list(records)


def supports_init_parameter(cls: Any, name: str) -> bool:
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return True
    return name in signature.parameters


def build_sft_config(config: Dict[str, Any], output_dir: Path, use_bf16: bool) -> Any:
    from trl import SFTConfig

    max_seq_length = int(config.get("max_seq_length", 256))
    values: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(config.get("batch_size", 2)),
        "per_device_eval_batch_size": int(config.get("eval_batch_size", 2)),
        "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(config.get("learning_rate", 2e-4)),
        "num_train_epochs": float(config.get("num_train_epochs", 1)),
        "optim": str(config.get("optimizer", "adamw_8bit")),
        "weight_decay": float(config.get("weight_decay", 0.01)),
        "warmup_steps": int(config.get("warmup_steps", 10)),
        "logging_steps": int(config.get("logging_steps", 5)),
        "save_steps": int(config.get("save_steps", 50)),
        "save_strategy": str(config.get("save_strategy", "steps")),
        "seed": int(config.get("seed", 3407)),
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "packing": bool(config.get("packing", False)),
        "dataset_text_field": "text",
        "dataset_num_proc": int(config.get("dataset_num_proc", 1)),
        "report_to": str(config.get("report_to", "none")),
    }

    max_steps = config.get("max_steps", None)
    if max_steps is not None and int(max_steps) > 0:
        values["max_steps"] = int(max_steps)

    eval_strategy = str(config.get("eval_strategy", "steps"))
    eval_steps = int(config.get("eval_steps", 50))
    if supports_init_parameter(SFTConfig, "eval_strategy"):
        values["eval_strategy"] = eval_strategy
    elif supports_init_parameter(SFTConfig, "evaluation_strategy"):
        values["evaluation_strategy"] = eval_strategy
    if supports_init_parameter(SFTConfig, "eval_steps"):
        values["eval_steps"] = eval_steps

    if supports_init_parameter(SFTConfig, "max_seq_length"):
        values["max_seq_length"] = max_seq_length
    elif supports_init_parameter(SFTConfig, "max_length"):
        values["max_length"] = max_seq_length

    filtered = {key: value for key, value in values.items() if supports_init_parameter(SFTConfig, key)}
    return SFTConfig(**filtered)


def print_hyperparameters(config: Dict[str, Any], labels: List[str]) -> None:
    fields = [
        "model_name",
        "max_seq_length",
        "load_in_4bit",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "optimizer",
        "num_train_epochs",
        "max_steps",
        "weight_decay",
        "warmup_steps",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
    ]
    summary = {field: config.get(field) for field in fields}
    summary["num_labels"] = len(labels)
    print("Training hyperparameters:")
    print(json.dumps(summary, indent=2))


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BANKING77 with Unsloth.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the training YAML config.")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = read_yaml(config_path)
    project_root = project_root_from_config(config_path)
    seed = int(config.get("seed", 3407))
    set_seed(seed)

    output_dir = resolve_path(str(config.get("output_dir", "outputs")), project_root)
    sample_data_dir = resolve_path(str(config.get("sample_data_dir", "sample_data")), project_root)
    train_file = sample_data_dir / "train.csv"
    val_file = sample_data_dir / "val.csv"
    label_mapping_path = sample_data_dir / "label_mapping.json"
    checkpoint_dir = output_dir / "checkpoint"

    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            "Preprocessed train/val CSV files were not found. "
            "Run: python3 scripts/preprocess_data.py --config configs/train.yaml"
        )

    label_mapping = load_label_mapping(label_mapping_path)
    labels = [str(label) for label in label_mapping["labels"]]
    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)

    print_hyperparameters(config, labels)
    print(f"Training examples: {len(train_df)}")
    print(f"Validation examples: {len(val_df)}")
    print(f"Selected labels ({len(labels)}): {', '.join(labels)}")
    if not torch.cuda.is_available():
        print(
            "Warning: CUDA GPU was not detected. Unsloth fine-tuning is intended "
            "for a CUDA environment such as Google Colab or Kaggle GPU."
        )

    try:
        from unsloth import FastLanguageModel
        from trl import SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Missing training dependencies. Install requirements.txt in a CUDA environment before running training."
        ) from exc

    max_seq_length = int(config.get("max_seq_length", 256))
    model_name = str(config.get("model_name"))
    if not model_name:
        raise ValueError("train.yaml must define model_name.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=bool(config.get("load_in_4bit", True)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(config.get("lora_r", 16)),
        target_modules=list(config.get("target_modules", [])),
        lora_alpha=int(config.get("lora_alpha", 16)),
        lora_dropout=float(config.get("lora_dropout", 0.0)),
        bias=str(config.get("lora_bias", "none")),
        use_gradient_checkpointing=config.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(config.get("random_state", seed)),
        max_seq_length=max_seq_length,
        use_rslora=bool(config.get("use_rslora", False)),
        loftq_config=None,
    )

    eos_token = tokenizer.eos_token or ""
    train_dataset = dataframe_to_sft_dataset(train_df, labels, eos_token)
    val_dataset = dataframe_to_sft_dataset(val_df, labels, eos_token)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    trainer_args = build_sft_config(config, output_dir, use_bf16)

    trainer_kwargs = {"model": model, "args": trainer_args, "train_dataset": train_dataset, "eval_dataset": val_dataset}
    try:
        trainer = SFTTrainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = SFTTrainer(**trainer_kwargs, tokenizer=tokenizer)

    train_result = trainer.train()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    with (checkpoint_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with (checkpoint_dir / "train_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with (checkpoint_dir / "effective_train_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")

    train_metrics = getattr(train_result, "metrics", {}) or {}
    with (checkpoint_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(train_metrics, f, indent=2, ensure_ascii=False)
        f.write("\n")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_name": model_name,
        "checkpoint_path": relative_or_absolute(checkpoint_dir, project_root),
        "num_labels": len(labels),
        "labels": labels,
        "train_examples": int(len(train_df)),
        "validation_examples": int(len(val_df)),
        "train_file": relative_or_absolute(train_file, project_root),
        "validation_file": relative_or_absolute(val_file, project_root),
        "label_mapping_path": relative_or_absolute(label_mapping_path, project_root),
        "max_seq_length": max_seq_length,
        "load_in_4bit": bool(config.get("load_in_4bit", True)),
        "training": {
            "batch_size": int(config.get("batch_size", 2)),
            "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps", 4)),
            "learning_rate": float(config.get("learning_rate", 2e-4)),
            "optimizer": str(config.get("optimizer", "adamw_8bit")),
            "num_train_epochs": float(config.get("num_train_epochs", 1)),
            "max_steps": config.get("max_steps"),
            "warmup_steps": int(config.get("warmup_steps", 10)),
            "weight_decay": float(config.get("weight_decay", 0.01)),
        },
        "lora": {
            "r": int(config.get("lora_r", 16)),
            "alpha": int(config.get("lora_alpha", 16)),
            "dropout": float(config.get("lora_dropout", 0.0)),
            "target_modules": list(config.get("target_modules", [])),
        },
    }
    with (checkpoint_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Saved fine-tuned checkpoint and tokenizer to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
