#!/usr/bin/env python3
"""Run preprocessing, training, and evaluation for one experiment config."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import yaml


def run_command(command: List[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def experiment_name_from_config(path: Path) -> str:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    configured_name = data.get("experiment_name")
    if configured_name:
        return str(configured_name)
    return path.stem


def copy_if_exists(source: Path, destination: Path) -> None:
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a BANKING77 Unsloth experiment.")
    parser.add_argument("--train_config", required=True, help="Training config YAML.")
    parser.add_argument("--inference_config", default="configs/inference.yaml", help="Inference config YAML.")
    parser.add_argument("--test_file", default="sample_data/test.csv", help="Test CSV to evaluate after training.")
    args = parser.parse_args()

    train_config = Path(args.train_config)
    inference_config = Path(args.inference_config)
    experiment_name = experiment_name_from_config(train_config)

    run_command([sys.executable, "scripts/preprocess_data.py", "--config", str(train_config)])
    run_command([sys.executable, "scripts/train.py", "--config", str(train_config)])
    run_command(
        [sys.executable, "scripts/evaluate.py", "--config", str(inference_config), "--test_file", args.test_file]
    )

    snapshot_dir = Path("outputs") / "experiments" / experiment_name
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    copy_if_exists(train_config, snapshot_dir / train_config.name)
    copy_if_exists(inference_config, snapshot_dir / inference_config.name)
    for name in [
        "eval_results.json",
        "classification_report.txt",
        "predictions.csv",
        "confusion_pairs.csv",
        "confusion_matrix.csv",
    ]:
        copy_if_exists(Path("outputs") / name, snapshot_dir / name)

    print(f"Experiment artifacts copied to: {snapshot_dir}")


if __name__ == "__main__":
    main()
