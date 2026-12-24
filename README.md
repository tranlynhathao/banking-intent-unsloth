# Banking Intent Detection with BANKING77 and Unsloth

## Overview

This project fine-tunes a small instruction model for banking intent classification. It uses a selected subset of BANKING77, where each customer message is mapped to one banking support intent.

The model receives a customer message and predicts one intent label. Training is done with Unsloth using LoRA/QLoRA-style fine-tuning on `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`.

The project is script-based. The notebook is only a Kaggle running aid and is not the main deliverable.

## Dataset

The dataset is BANKING77 (`PolyAI/banking77`), a banking customer support intent dataset.

For this assignment I used 15 selected intent labels:

- train: 1332 examples
- validation: 167 examples
- test: 180 examples

The train and validation files are sampled from the original BANKING77 train split. The test file is sampled only from the original BANKING77 test split. This keeps the final test set separate from the training data and avoids train/test leakage.

## Selected Intent Labels

`card_arrival`, `card_delivery_estimate`, `card_not_working`, `cash_withdrawal_charge`, `cash_withdrawal_not_recognised`, `change_pin`, `compromised_card`, `contactless_not_working`, `declined_card_payment`, `declined_cash_withdrawal`, `lost_or_stolen_card`, `beneficiary_not_allowed`, `cancel_transfer`, `pending_transfer`, `request_refund`

## Method

The preprocessing script normalizes text by stripping extra whitespace and collapsing repeated spaces. It also creates `label`, `label_id`, and `label_mapping.json` so the label order is consistent across train, validation, and test files.

The model is trained as a prompt-based generative classifier. Each training example asks the model to classify a banking message into one of the allowed labels, and the target answer is exactly the label string.

Fine-tuning uses Unsloth `FastLanguageModel`, 4-bit loading, LoRA adapters, and TRL `SFTTrainer`. The trained checkpoint is saved to `outputs/checkpoint`. Inference is done through `IntentClassification` in `scripts/inference.py`, where `model_path` points to `configs/inference.yaml`.

## Repository Structure

```text
configs/
  train.yaml
  inference.yaml
  experiments/
scripts/
  preprocess_data.py
  train.py
  evaluate.py
  inference.py
  run_experiment.py
sample_data/
  train.csv
  val.csv
  test.csv
  label_mapping.json
outputs/
  eval_results.json
  classification_report.txt
  predictions.csv
  confusion_pairs.csv
  confusion_matrix.csv
README.md
requirements.txt
train.sh
inference.sh
23127187.txt
```

## Environment Setup

The successful run used Kaggle with T4 x2. P100 may show PyTorch or Unsloth compatibility warnings with recent package versions.

For Kaggle or Colab GPU:

```bash
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

For local macOS checks, do not install the full Unsloth requirements into the Homebrew system Python. Create a virtual environment and install the lightweight local requirements instead:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-local.txt
```

The local setup is enough for syntax checks and preprocessing. Full Unsloth training and checkpoint inference should be run on Kaggle or Colab GPU.

## Data Preprocessing

```bash
python3 scripts/preprocess_data.py --config configs/train.yaml
```

This creates:

- `sample_data/train.csv`
- `sample_data/val.csv`
- `sample_data/test.csv`
- `sample_data/label_mapping.json`

## Training

Run the default pipeline:

```bash
bash train.sh
```

The final run used the more-data 3-epoch setting:

```bash
bash train.sh configs/experiments/train_more_data_3epochs.yaml
```

The training script saves the fine-tuned checkpoint and tokenizer to:

```text
outputs/checkpoint
```

## Evaluation

```bash
python3 scripts/evaluate.py --config configs/inference.yaml --test_file sample_data/test.csv
```

The evaluation script saves:

- `outputs/eval_results.json`
- `outputs/classification_report.txt`
- `outputs/predictions.csv`
- `outputs/confusion_pairs.csv`
- `outputs/confusion_matrix.csv`

Some intent pairs are close in meaning, so I also saved confusion analysis files.

## Results

Final Kaggle run result:

- Final test accuracy: 0.9556
- Correct predictions: 172/180
- Macro F1: 0.9548
- Weighted F1: 0.9548
- Inference mode: `generate` and `label_scoring` give the same result

The model performs well on the selected BANKING77 test subset. Most mistakes were between intent pairs that are close in meaning, such as `card_arrival` vs `card_delivery_estimate` or `request_refund` vs `cancel_transfer`.

## Inference

CLI example:

```bash
python3 scripts/inference.py --config configs/inference.yaml --message "The ATM gave me less cash than expected but my balance was still reduced."
```

Expected style:

```text
Predicted intent: cash_withdrawal_not_recognised
```

## Inference Class Usage

```python
from scripts.inference import IntentClassification

classifier = IntentClassification("configs/inference.yaml")
predicted_label = classifier("My card was stolen and I need to block it right away.")
print(predicted_label)
```

Required interface:

```python
class IntentClassification:
    def __init__(self, model_path):
        ...

    def __call__(self, message):
        ...
        return predicted_label
```

## Video Demo

Video demo link: [google drive link](https://drive.google.com/file/d/17F_AXEqNOLj1Y9QhSCq822l_GZXI2YRW/view?usp=sharing)

## Submission

The submitted file is `23127187.txt`. It contains the GitHub repository link.

No separate report is required.

## Notes

The trained checkpoint is produced by running the training script and saved to `outputs/checkpoint`. Because the checkpoint can be large, it may be excluded from GitHub. The evaluation artifacts are included to show the final run results.

Checkpoint download link: [google drive link](https://drive.google.com/file/d/1p3AiwwfJuRb5oN2saUshva1l3kE1auE0/view?usp=sharing)

If the checkpoint is not included in the repository, it can be regenerated with the training command above.
