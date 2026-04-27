#!/usr/bin/env python3
"""Create a balanced BANKING77 subset for intent classification.

The assignment asks for BANKING77 to be loaded with Hugging Face datasets.
This script uses `datasets.load_dataset("PolyAI/banking77")` by default. If a
newer `datasets` version rejects that legacy dataset script, it still uses the
Hugging Face `datasets` CSV builder to load the original BANKING77 CSV files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml


ORIGINAL_TRAIN_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
ORIGINAL_TEST_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"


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


def normalize_text(text: Any) -> str:
    """Keep English content intact while normalizing surrounding whitespace."""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def configure_hf_cache(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    """Keep Hugging Face cache files inside the repository-local ignored cache."""
    hf_cache_dir = config.get("hf_cache_dir")
    if not hf_cache_dir:
        return {}

    cache_root = resolve_path(str(hf_cache_dir), project_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")
    return {"cache_dir": str(cache_root / "datasets")}


def load_banking77(config: Dict[str, Any], project_root: Path) -> Tuple[pd.DataFrame, List[str], str]:
    dataset_name = str(config.get("dataset_name", "PolyAI/banking77"))
    load_kwargs = configure_hf_cache(config, project_root)
    try:
        from datasets import load_dataset

        dataset = load_dataset(dataset_name, **load_kwargs)
        if "train" not in dataset:
            raise ValueError(f"Dataset {dataset_name!r} does not contain a train split.")

        label_names = list(dataset["train"].features["label"].names)
        frames: List[pd.DataFrame] = []
        for split_name, split in dataset.items():
            split_df = split.to_pandas()
            split_df["label"] = split_df["label"].map(lambda item: label_names[int(item)])
            split_df["source_split"] = split_name
            frames.append(split_df[["text", "label", "source_split"]])

        return pd.concat(frames, ignore_index=True), label_names, "huggingface_datasets"
    except Exception as exc:
        if not bool(config.get("allow_original_csv_fallback", True)):
            raise RuntimeError(
                "Failed to load BANKING77 with Hugging Face datasets. "
                "Install the requirements or enable allow_original_csv_fallback."
            ) from exc

        print(
            "Warning: could not load PolyAI/banking77 directly. "
            "Loading the original BANKING77 CSV files with the Hugging Face "
            f"datasets CSV builder instead. Original error: {exc}",
            file=sys.stderr,
        )
        try:
            dataset = load_dataset(
                "csv", data_files={"train": ORIGINAL_TRAIN_URL, "test": ORIGINAL_TEST_URL}, **load_kwargs
            )
        except Exception as csv_exc:
            raise RuntimeError(
                "Failed to load BANKING77 via both PolyAI/banking77 and the datasets CSV builder fallback."
            ) from csv_exc

        frames = []
        for split_name, split in dataset.items():
            split_df = split.to_pandas()
            if "category" not in split_df.columns:
                raise ValueError("Fallback CSV files must contain a category column.")
            split_df = split_df.rename(columns={"category": "label"})
            split_df["source_split"] = split_name
            frames.append(split_df[["text", "label", "source_split"]])
        df = pd.concat(frames, ignore_index=True)
        label_names = sorted(df["label"].dropna().astype(str).unique().tolist())
        return (df, label_names, "huggingface_datasets_csv_builder_original_polyai_urls")


def select_labels(available_labels: Sequence[str], config: Dict[str, Any]) -> List[str]:
    configured = config.get("selected_labels") or []
    if configured:
        selected = [str(label) for label in configured]
        missing = sorted(set(selected) - set(available_labels))
        if missing:
            raise ValueError("Configured labels are not present in BANKING77: " + ", ".join(missing))
        return selected

    num_labels = int(config.get("num_labels", 15))
    if num_labels < 1:
        raise ValueError("num_labels must be at least 1.")
    if num_labels > len(available_labels):
        raise ValueError(f"num_labels={num_labels} exceeds available labels={len(available_labels)}.")

    strategy = str(config.get("label_selection_strategy", "seeded")).lower()
    if strategy == "first":
        return list(available_labels[:num_labels])

    seed = int(config.get("seed", config.get("random_state", 3407)))
    rng = random.Random(seed)
    sampled = rng.sample(list(available_labels), num_labels)
    order = {label: idx for idx, label in enumerate(available_labels)}
    return sorted(sampled, key=lambda label: order[label])


def validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    if train_ratio <= 0:
        raise ValueError("train_ratio must be greater than 0.")
    if val_ratio < 0 or test_ratio <= 0:
        raise ValueError("val_ratio must be >= 0 and test_ratio must be > 0.")
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError(f"train_ratio + val_ratio + test_ratio must sum to 1.0; got {ratio_sum:.4f}.")


def allocate_split_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Dict[str, int]:
    requested = [("train", train_ratio), ("val", val_ratio), ("test", test_ratio)]
    active = [(name, ratio) for name, ratio in requested if ratio > 0]
    if total < len(active):
        raise ValueError(f"Need at least {len(active)} examples per label for the requested splits; got {total}.")

    counts = {name: int(np.floor(total * ratio)) for name, ratio in active}
    for name, _ in active:
        counts[name] = max(1, counts[name])

    while sum(counts.values()) > total:
        candidates = [name for name in ("val", "test", "train") if counts.get(name, 0) > 1]
        if not candidates:
            raise ValueError(f"Could not allocate split counts for {total} examples.")
        counts[candidates[0]] -= 1

    while sum(counts.values()) < total:
        counts["train"] = counts.get("train", 0) + 1

    counts.setdefault("val", 0)
    counts.setdefault("test", 0)
    return counts


def allocate_train_val_counts(total: int, train_ratio: float, val_ratio: float) -> Dict[str, int]:
    if total <= 0:
        return {"train": 0, "val": 0}
    if val_ratio <= 0 or total == 1:
        return {"train": total, "val": 0}

    ratio_sum = train_ratio + val_ratio
    val_count = max(1, int(round(total * (val_ratio / ratio_sum))))
    val_count = min(val_count, total - 1)
    train_count = total - val_count
    return {"train": train_count, "val": val_count}


def sample_label_split(
    label_df: pd.DataFrame,
    label: str,
    label_id: int,
    requested_counts: Dict[str, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    if "source_split" not in label_df.columns:
        raise ValueError("Expected a source_split column from BANKING77 loading.")

    train_pool = label_df[label_df["source_split"].astype(str) != "test"].copy()
    test_pool = label_df[label_df["source_split"].astype(str) == "test"].copy()
    if train_pool.empty:
        raise ValueError(f"No original BANKING77 train examples found for label: {label}")
    if test_pool.empty:
        raise ValueError(f"No original BANKING77 test examples found for label: {label}")

    train_val_requested = requested_counts["train"] + requested_counts["val"]
    train_val_available = len(train_pool)
    train_val_n = min(train_val_requested, train_val_available)
    if train_val_n < train_val_requested:
        print(
            f"Warning: label {label!r} has only {train_val_available} original train examples; "
            f"requested {train_val_requested} train/val examples.",
            file=sys.stderr,
        )

    test_available = len(test_pool)
    test_n = min(requested_counts["test"], test_available)
    if test_n < requested_counts["test"]:
        print(
            f"Warning: label {label!r} has only {test_available} original test examples; "
            f"requested {requested_counts['test']} test examples.",
            file=sys.stderr,
        )

    train_val_counts = allocate_train_val_counts(train_val_n, train_ratio, val_ratio)
    sampled_train_val = train_pool.sample(n=train_val_n, random_state=seed).reset_index(drop=True)
    sampled_test = test_pool.sample(n=test_n, random_state=seed + 10_000).reset_index(drop=True)

    train_end = train_val_counts["train"]
    val_end = train_end + train_val_counts["val"]
    split_frames = {
        "train": sampled_train_val.iloc[:train_end],
        "val": sampled_train_val.iloc[train_end:val_end],
        "test": sampled_test,
    }
    rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for split_name, split_df in split_frames.items():
        for _, row in split_df.iterrows():
            rows[split_name].append({"text": normalize_text(row["text"]), "label": label, "label_id": label_id})
    return rows


def build_subset(
    df: pd.DataFrame, selected_labels: Sequence[str], config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    seed = int(config.get("random_state", config.get("seed", 3407)))
    samples_per_label = int(config.get("samples_per_label", 80))
    train_ratio = float(config.get("train_ratio", 0.8))
    val_ratio = float(config.get("val_ratio", 0.1))
    test_ratio = float(config.get("test_ratio", 0.1))
    validate_split_ratios(train_ratio, val_ratio, test_ratio)

    label_to_id = {label: idx for idx, label in enumerate(selected_labels)}
    split_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for label in selected_labels:
        label_id = label_to_id[label]
        label_df = df[df["label"] == label].copy()
        if label_df.empty:
            raise ValueError(f"No examples found for selected label: {label}")

        label_df["text"] = label_df["text"].map(normalize_text)
        label_df = label_df[label_df["text"].str.len() > 0]
        if label_df.empty:
            raise ValueError(f"All examples are empty after cleaning for label: {label}")

        if samples_per_label > 0:
            requested_total = samples_per_label
        else:
            requested_total = len(label_df)

        requested_counts = allocate_split_counts(requested_total, train_ratio, val_ratio, test_ratio)
        rows = sample_label_split(label_df, label, label_id, requested_counts, train_ratio, val_ratio, seed + label_id)
        for split_name in ("train", "val", "test"):
            split_rows[split_name].extend(rows[split_name])

    output_frames = {}
    for split_name, rows in split_rows.items():
        frame = pd.DataFrame(rows, columns=["text", "label", "label_id"])
        if not frame.empty:
            frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        output_frames[split_name] = frame

    mapping = {
        "label_to_id": label_to_id,
        "id_to_label": {str(idx): label for label, idx in label_to_id.items()},
        "labels": list(selected_labels),
    }
    return output_frames["train"], output_frames["val"], output_frames["test"], mapping


def print_stats(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, labels: Sequence[str], source: str
) -> None:
    print(f"Data source: {source}")
    print(f"Selected labels ({len(labels)}): {', '.join(labels)}")
    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        print(f"\n{split_name}: {len(frame)} examples")
        counts = frame["label"].value_counts().reindex(labels, fill_value=0)
        for label, count in counts.items():
            print(f"  {label}: {int(count)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess a BANKING77 subset.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the training YAML config.")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = read_yaml(config_path)
    project_root = project_root_from_config(config_path)

    df, available_labels, source = load_banking77(config, project_root)
    df["text"] = df["text"].map(normalize_text)
    df["label"] = df["label"].astype(str)
    df = df[(df["text"].str.len() > 0) & (df["label"].str.len() > 0)]

    selected_labels = select_labels(available_labels, config)
    train_df, val_df, test_df, label_mapping = build_subset(df, selected_labels, config)

    output_dir = resolve_path(str(config.get("sample_data_dir", "sample_data")), project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    val_df.to_csv(output_dir / "val.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    test_df.to_csv(output_dir / "test.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    label_mapping["source_dataset"] = str(config.get("dataset_name", "PolyAI/banking77"))
    label_mapping["data_source_used"] = source
    label_mapping["split_strategy"] = (
        "train/val sampled from original BANKING77 train split; test sampled only from original BANKING77 test split"
    )
    label_mapping["text_normalization"] = "strip whitespace and collapse repeated spaces"
    with (output_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print_stats(train_df, val_df, test_df, selected_labels, source)
    print(f"\nSaved preprocessed files to: {output_dir}")


if __name__ == "__main__":
    main()
