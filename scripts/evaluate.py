#!/usr/bin/env python3
"""Evaluate the standalone intent classifier on the BANKING77 test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from inference import IntentClassification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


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


def load_labels(mapping_path: Path) -> List[str]:
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"Label mapping file not found: {mapping_path}. "
            "Run preprocessing or update label_mapping_path in configs/inference.yaml."
        )
    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if "labels" in mapping:
        labels = [str(label) for label in mapping["labels"]]
    elif "label_to_id" in mapping:
        label_to_id = {str(k): int(v) for k, v in mapping["label_to_id"].items()}
        labels = [label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    else:
        raise ValueError("Label mapping must contain labels or label_to_id.")
    if not labels:
        raise ValueError(f"Label mapping contains no labels: {mapping_path}")
    return labels


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def build_confusion_pairs(predictions_df: pd.DataFrame) -> pd.DataFrame:
    mistakes = predictions_df[~predictions_df["is_correct"]]
    if mistakes.empty:
        return pd.DataFrame(columns=["true_label", "predicted_label", "count"])
    return (
        mistakes.groupby(["true_label", "predicted_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["count", "true_label", "predicted_label"], ascending=[False, True, True])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate intent classification.")
    parser.add_argument("--config", default="configs/inference.yaml", help="Path to inference YAML config.")
    parser.add_argument("--test_file", default="sample_data/test.csv", help="Path to the independent test CSV.")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = read_yaml(config_path)
    project_root = project_root_from_config(config_path)

    output_dir = resolve_path(str(config.get("output_dir", "outputs")), project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = resolve_path(str(config.get("checkpoint_path", "")), project_root)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint path not found: {checkpoint_path}. "
            "Run training first or update checkpoint_path in configs/inference.yaml."
        )

    test_file = resolve_path(args.test_file, project_root)
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}. Run preprocessing first.")

    label_mapping_path = resolve_path(str(config.get("label_mapping_path", "")), project_root)
    labels = load_labels(label_mapping_path)

    test_df = pd.read_csv(test_file)
    required = {"text", "label"}
    missing = required - set(test_df.columns)
    if missing:
        raise ValueError(f"Test CSV is missing columns: {', '.join(sorted(missing))}")
    if test_df.empty:
        raise ValueError(f"Test CSV is empty: {test_file}")

    classifier = IntentClassification(args.config)
    y_true = [str(label) for label in test_df["label"].tolist()]
    y_pred = []

    for idx, message in enumerate(test_df["text"].tolist(), start=1):
        prediction = classifier(str(message))
        y_pred.append(prediction)
        if idx % 25 == 0 or idx == len(test_df):
            print(f"Predicted {idx}/{len(test_df)} examples")

    predictions_df = pd.DataFrame(
        {"text": test_df["text"].astype(str), "true_label": y_true, "predicted_label": y_pred}
    )
    predictions_df["is_correct"] = predictions_df["true_label"] == predictions_df["predicted_label"]

    report_labels = labels + sorted(set(y_pred) - set(labels))
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=report_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=report_labels, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, labels=report_labels, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=report_labels)
    confusion_df = pd.DataFrame(matrix, index=report_labels, columns=report_labels)
    confusion_pairs_df = build_confusion_pairs(predictions_df)

    correct_count = int(predictions_df["is_correct"].sum())
    total_count = int(len(predictions_df))
    results = {
        "test_file": relative_or_absolute(test_file, project_root),
        "checkpoint_path": relative_or_absolute(checkpoint_path, project_root),
        "inference_mode": str(config.get("inference_mode", "generate")),
        "num_examples": total_count,
        "correct": correct_count,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "labels": report_labels,
        "confusion_matrix": matrix.tolist(),
        "top_confusions": confusion_pairs_df.head(10).to_dict(orient="records"),
    }

    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    confusion_pairs_df.to_csv(output_dir / "confusion_pairs.csv", index=False)
    confusion_df.to_csv(output_dir / "confusion_matrix.csv", index_label="true_label")
    with (output_dir / "eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with (output_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report)
        f.write("\n")

    print("\nEvaluation complete")
    print(f"Final test accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Correct predictions: {correct_count}/{total_count}")
    print("\nTop confused label pairs:")
    if confusion_pairs_df.empty:
        print("  None")
    else:
        for _, row in confusion_pairs_df.head(10).iterrows():
            print(f"  {row['true_label']} -> {row['predicted_label']}: {int(row['count'])}")
    print(f"\nSaved results to: {output_dir}")


if __name__ == "__main__":
    main()
