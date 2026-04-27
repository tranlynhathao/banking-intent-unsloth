#!/usr/bin/env python3
"""Standalone inference interface for the BANKING77 intent classifier."""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml


def read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Inference config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Inference config must contain a YAML mapping: {path}")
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
        raise FileNotFoundError(f"Label mapping not found: {mapping_path}. Run preprocessing first.")
    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if "labels" in mapping:
        labels = [str(label) for label in mapping["labels"]]
    elif "label_to_id" in mapping:
        label_to_id = {str(k): int(v) for k, v in mapping["label_to_id"].items()}
        labels = [label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    elif "id_to_label" in mapping:
        id_to_label = {int(k): str(v) for k, v in mapping["id_to_label"].items()}
        labels = [label for _, label in sorted(id_to_label.items())]
    else:
        raise ValueError("Label mapping must contain labels, label_to_id, or id_to_label.")

    if not labels:
        raise ValueError(f"No labels found in label mapping: {mapping_path}")
    return labels


def build_prompt(message: str, labels: List[str]) -> str:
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


def normalize_candidate(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"^(predicted\s+intent|intent|label|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^the\s+intent\s+is\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^the\s+label\s+is\s+", "", text, flags=re.IGNORECASE)
    text = text.strip("`'\" .,:;!?")
    text = re.sub(r"[\s-]+", "_", text)
    text = re.sub(r"[^a-z0-9_]+", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def clean_generation(text: str) -> str:
    text = str(text).strip()
    if "Answer:" in text:
        text = text.split("Answer:")[-1]
    for separator in ("\n", "<|im_end|>", "<|endoftext|>"):
        if separator in text:
            text = text.split(separator)[0]
    return normalize_candidate(text)


def map_to_valid_label(candidate: str, generated_text: str, labels: List[str]) -> str:
    label_lookup = {normalize_candidate(label): label for label in labels}
    normalized_candidate = normalize_candidate(candidate)
    normalized_generated = normalize_candidate(generated_text)

    if normalized_candidate in label_lookup:
        return label_lookup[normalized_candidate]

    for normalized_label, label in sorted(label_lookup.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"(^|_){re.escape(normalized_label)}($|_)", normalized_generated):
            return label

    matches = difflib.get_close_matches(normalized_candidate, list(label_lookup.keys()), n=1, cutoff=0.75)
    if matches:
        return label_lookup[matches[0]]

    fallback = labels[0]
    print(
        "Warning: generated intent could not be safely mapped to a valid label; "
        f"falling back to {fallback!r}. Raw output: {generated_text!r}",
        file=sys.stderr,
    )
    return fallback


def get_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_inputs(tokenizer: Any, prompt: str, max_seq_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
    inputs = tokenizer(
        [prompt], return_tensors="pt", truncation=True, max_length=max_seq_length, add_special_tokens=True
    )
    return {key: value.to(device) for key, value in inputs.items()}


def predict_by_generation(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    labels: List[str],
    max_seq_length: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
) -> str:
    device = get_model_device(model)
    inputs = prepare_inputs(tokenizer, prompt, max_seq_length, device)

    generation_config = copy.deepcopy(model.generation_config)
    generation_config.max_new_tokens = max_new_tokens
    generation_config.max_length = None
    generation_config.do_sample = do_sample
    generation_config.pad_token_id = tokenizer.pad_token_id
    generation_config.eos_token_id = tokenizer.eos_token_id
    if do_sample:
        generation_config.temperature = temperature
    else:
        generation_config.temperature = 1.0

    with torch.no_grad():
        outputs = model.generate(**inputs, generation_config=generation_config)

    input_length = inputs["input_ids"].shape[-1]
    generated_ids = outputs[0][input_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    cleaned = clean_generation(generated_text)
    return map_to_valid_label(cleaned, generated_text, labels)


def average_label_loss(
    model: torch.nn.Module, tokenizer: Any, prompt: str, label: str, max_seq_length: int, device: torch.device
) -> float:
    prompt_ids = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_seq_length, add_special_tokens=True
    )["input_ids"][0]
    label_ids = tokenizer(label, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if label_ids.numel() == 0:
        return float("inf")

    input_ids = torch.cat([prompt_ids, label_ids], dim=0)
    prompt_length = int(prompt_ids.numel())
    if input_ids.numel() > max_seq_length:
        overflow = int(input_ids.numel() - max_seq_length)
        prompt_ids = prompt_ids[overflow:]
        prompt_length = int(prompt_ids.numel())
        input_ids = torch.cat([prompt_ids, label_ids], dim=0)

    labels_tensor = input_ids.clone()
    labels_tensor[:prompt_length] = -100
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids.unsqueeze(0).to(device),
            attention_mask=attention_mask.unsqueeze(0).to(device),
            labels=labels_tensor.unsqueeze(0).to(device),
        )
    return float(outputs.loss.detach().cpu().item())


def predict_by_label_scoring(
    model: torch.nn.Module, tokenizer: Any, prompt: str, labels: List[str], max_seq_length: int
) -> str:
    device = get_model_device(model)
    scores = [(average_label_loss(model, tokenizer, prompt, label, max_seq_length, device), label) for label in labels]
    scores.sort(key=lambda item: (item[0], item[1]))
    return scores[0][1]


class IntentClassification:
    def __init__(self, model_path):
        config_path = Path(model_path)
        self.config = read_yaml(config_path)
        self.project_root = project_root_from_config(config_path)

        checkpoint_path = resolve_path(str(self.config["checkpoint_path"]), self.project_root)
        label_mapping_path = resolve_path(str(self.config["label_mapping_path"]), self.project_root)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint path not found: {checkpoint_path}. Train the model first or update configs/inference.yaml."
            )

        self.labels = load_labels(label_mapping_path)
        self.max_seq_length = int(self.config.get("max_seq_length", 256))
        self.max_new_tokens = int(self.config.get("max_new_tokens", 8))
        self.inference_mode = str(self.config.get("inference_mode", "generate")).strip().lower()
        self.do_sample = bool(self.config.get("do_sample", False))
        self.temperature = float(self.config.get("temperature", 0.0))

        if self.inference_mode not in {"generate", "label_scoring"}:
            raise ValueError(
                f"inference_mode must be either 'generate' or 'label_scoring'; got {self.inference_mode!r}."
            )

        try:
            # Kaggle / Unsloth compatibility patch: expose torch._inductor.config
            try:
                import torch._inductor as _torch_inductor
                import torch._inductor.config as _torch_inductor_config

                if not hasattr(_torch_inductor, "config"):
                    _torch_inductor.config = _torch_inductor_config
            except Exception:
                pass
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError("Unsloth is required for inference. Install requirements.txt first.") from exc

        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(checkpoint_path),
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=bool(self.config.get("load_in_4bit", True)),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        FastLanguageModel.for_inference(self.model)

    def __call__(self, message):
        if not isinstance(message, str):
            raise TypeError("message must be a string.")
        prompt = build_prompt(message.strip(), self.labels)

        if self.inference_mode == "label_scoring":
            predicted_label = predict_by_label_scoring(
                self.model, self.tokenizer, prompt, self.labels, self.max_seq_length
            )
        else:
            predicted_label = predict_by_generation(
                self.model,
                self.tokenizer,
                prompt,
                self.labels,
                self.max_seq_length,
                self.max_new_tokens,
                self.do_sample,
                self.temperature,
            )
        return predicted_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-message intent inference.")
    parser.add_argument("--config", default="configs/inference.yaml", help="Path to the inference YAML config.")
    parser.add_argument("--message", required=True, help="Customer message to classify.")
    args = parser.parse_args()

    classifier = IntentClassification(args.config)
    label = classifier(args.message)
    print(f"Predicted intent: {label}")


if __name__ == "__main__":
    main()
