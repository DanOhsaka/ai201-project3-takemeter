"""Classify a single r/nba post with the fine-tuned TakeMeter model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model_output" / "final"
ID2LABEL = {0: "analysis", 1: "hot_take", 2: "reaction"}

DEFAULT_EXAMPLES = [
    "The Wolves' drop coverage against PnR is why they're getting torched — opponents are 14-of-28 on above-the-break threes over the last 6 games.",
    "LeBron is washed and the Lakers should trade him while they still can.",
    "WHAT A DUNK OH MY GOD",
    "I don't even know what to say",
    "He's not top ten. Stop ranking him with all-time guys.",
]


def classify(text: str, model, tokenizer) -> tuple[str, float]:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(probs.argmax())
    return ID2LABEL[pred_id], float(probs[pred_id])


def main():
    parser = argparse.ArgumentParser(description="Classify r/nba discourse with TakeMeter")
    parser.add_argument("text", nargs="?", help="Post text to classify")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo examples")
    args = parser.parse_args()

    if not MODEL_DIR.exists():
        print(f"Model not found at {MODEL_DIR}")
        print("Run: python scripts/train_and_evaluate.py")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    texts = DEFAULT_EXAMPLES if args.demo or not args.text else [args.text]
    print("\nTakeMeter — r/nba discourse classifier\n" + "=" * 50)
    for text in texts:
        label, conf = classify(text, model, tokenizer)
        preview = text if len(text) <= 80 else text[:77] + "..."
        print(f"\nPost: {preview}")
        print(f"Label: {label}")
        print(f"Confidence: {conf:.1%}")


if __name__ == "__main__":
    main()
