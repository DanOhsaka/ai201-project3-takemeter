"""
TakeMeter training and evaluation pipeline.
Mirrors the course Colab notebook: split, fine-tune DistilBERT, Groq baseline, export results.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "labeled_posts.csv"
OUT_JSON = ROOT / "evaluation_results.json"
OUT_CM = ROOT / "confusion_matrix.png"

LABEL2ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"

GROQ_PROMPT = """You are classifying r/nba Reddit posts into exactly one label.

Labels:
- analysis: The post makes a structured argument backed by specific stats, film observations, or tactical reasoning. Evidence is verifiable.
- hot_take: A bold, confident opinion stated without substantive supporting evidence, or stats used decoratively rather than as real argument.
- reaction: An immediate emotional response to a play, game, or moment. Little to no argument — mostly expressing a feeling.

Rules:
- Choose exactly ONE label.
- Respond with ONLY the label name: analysis, hot_take, or reaction.
- No punctuation, explanation, or extra text.

Post:
{text}

Label:"""


def load_groq_key() -> str | None:
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key.strip()
    for env_path in [
        Path.home() / "OneDrive/Documents/AI201/ai201-project1-unofficial-guide-starter/.env",
        Path.home() / "OneDrive/Desktop/codepath AI engineering 201/ai201-project2-fitfindr-starter/.env",
    ]:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("GROQ_API_KEY"):
                    return line.split("=", 1)[1].strip()
    return None


def parse_groq_label(response: str) -> str | None:
    text = response.strip().lower()
    for label in LABEL2ID:
        if re.fullmatch(label.replace("_", "[ _]?"), text.replace(" ", "_")):
            return label
        if label in text:
            return label
    return None


def run_groq_baseline(test_df: pd.DataFrame) -> dict:
    from groq import Groq

    api_key = load_groq_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in environment or known .env files")

    client = Groq(api_key=api_key)
    preds = []
    unparsed = 0

    for text in test_df["text"]:
        msg = GROQ_PROMPT.format(text=text[:1500])
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": msg}],
            temperature=0,
            max_tokens=10,
        )
        raw = completion.choices[0].message.content or ""
        label = parse_groq_label(raw)
        if label is None:
            unparsed += 1
            label = "hot_take"  # fallback for metrics; tracked separately
        preds.append(label)

    y_true = test_df["label"].tolist()
    report = classification_report(y_true, preds, output_dict=True, zero_division=0)
    return {
        "model": "llama-3.3-70b-versatile (zero-shot Groq)",
        "accuracy": accuracy_score(y_true, preds),
        "classification_report": report,
        "predictions": preds,
        "unparsed_count": unparsed,
    }


def tokenize_dataset(df: pd.DataFrame, tokenizer) -> Dataset:
    frame = df.reset_index(drop=True).copy()
    frame["labels"] = frame["label"].map(LABEL2ID)
    ds = Dataset.from_pandas(frame[["text", "labels"]])

    def tok(batch):
        enc = tokenizer(
            batch["text"], truncation=True, padding="max_length", max_length=256
        )
        enc["labels"] = batch["labels"]
        return enc

    ds = ds.map(tok, batched=True, remove_columns=["text"])
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
    }


def plot_confusion_matrix(y_true, y_pred, out_path: Path):
    labels = list(LABEL2ID.keys())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("TakeMeter Fine-Tuned Model — Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return cm.tolist()


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_PATH}. Run scripts/build_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    df = df[df["label"].isin(LABEL2ID)].copy()

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=7, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=7, stratify=temp_df["label"]
    )

    print(f"Split sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print("Test label distribution:\n", test_df["label"].value_counts())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = tokenize_dataset(train_df, tokenizer)
    val_ds = tokenize_dataset(val_df, tokenizer)
    test_ds = tokenize_dataset(test_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=str(ROOT / "model_output"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        logging_steps=20,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("Fine-tuning DistilBERT...")
    trainer.train()
    trainer.save_model(str(ROOT / "model_output" / "final"))
    tokenizer.save_pretrained(str(ROOT / "model_output" / "final"))

    print("Evaluating fine-tuned model on test set...")
    pred_output = trainer.predict(test_ds)
    finetuned_preds = np.argmax(pred_output.predictions, axis=1)
    y_true_ids = test_df["label"].map(LABEL2ID).tolist()
    finetuned_labels = [ID2LABEL[i] for i in finetuned_preds]

    finetuned_report = classification_report(
        test_df["label"], finetuned_labels, output_dict=True, zero_division=0
    )
    finetuned_acc = accuracy_score(test_df["label"], finetuned_labels)

    cm = plot_confusion_matrix(test_df["label"].tolist(), finetuned_labels, OUT_CM)

    print("Running Groq zero-shot baseline on test set...")
    baseline = run_groq_baseline(test_df)

    # Sample classifications with confidence from fine-tuned model
    probs = torch.nn.functional.softmax(torch.tensor(pred_output.predictions), dim=-1).numpy()
    sample_rows = []
    for i in range(min(5, len(test_df))):
        row = test_df.iloc[i]
        conf = float(probs[i].max())
        sample_rows.append(
            {
                "text": row["text"][:200],
                "true_label": row["label"],
                "predicted_label": finetuned_labels[i],
                "confidence": round(conf, 4),
                "correct": row["label"] == finetuned_labels[i],
            }
        )

    # Wrong predictions for analysis
    wrong = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        if row["label"] != finetuned_labels[i]:
            wrong.append(
                {
                    "text": row["text"],
                    "true_label": row["label"],
                    "predicted_label": finetuned_labels[i],
                    "confidence": round(float(probs[i].max()), 4),
                }
            )

    results = {
        "community": "r/nba",
        "labels": list(LABEL2ID.keys()),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "hyperparameters": {
            "model": MODEL_NAME,
            "epochs": 3,
            "learning_rate": 2e-5,
            "batch_size": 16,
            "max_length": 256,
        },
        "baseline": {
            "model": baseline["model"],
            "accuracy": baseline["accuracy"],
            "per_class": {
                k: {
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "f1": v["f1-score"],
                    "support": v["support"],
                }
                for k, v in baseline["classification_report"].items()
                if k in LABEL2ID
            },
            "unparsed_responses": baseline["unparsed_count"],
        },
        "finetuned": {
            "model": MODEL_NAME,
            "accuracy": finetuned_acc,
            "per_class": {
                k: {
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "f1": v["f1-score"],
                    "support": v["support"],
                }
                for k, v in finetuned_report.items()
                if k in LABEL2ID
            },
            "confusion_matrix": {
                "labels": list(LABEL2ID.keys()),
                "matrix": cm,
            },
        },
        "sample_classifications": sample_rows,
        "wrong_predictions": wrong[:10],
        "comparison": {
            "accuracy_delta": finetuned_acc - baseline["accuracy"],
            "finetuned_better": finetuned_acc > baseline["accuracy"],
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nBaseline accuracy: {baseline['accuracy']:.3f}")
    print(f"Fine-tuned accuracy: {finetuned_acc:.3f}")
    print(f"Saved {OUT_JSON} and {OUT_CM}")


if __name__ == "__main__":
    main()
