"""Print a masked synthetic example only. No raw file or free-text input."""
import argparse
from transformers import AutoModelForTokenClassification
from corpus import ROOT, load
from train import DEVICE, tokenizer, encode, predict
from ner import hybrid, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="S0000")
    args = parser.parse_args()
    row = next((r for r in load("test") if r["id"] == args.id), None)
    if row is None:
        parser.error("Choose a synthetic ID from data/test.jsonl")
    model = AutoModelForTokenClassification.from_pretrained(
        ROOT / "models/best/RuBERT", local_files_only=True).to(DEVICE)
    pred, _ = predict(model, [row], encode([row], tokenizer("RuBERT")))
    print(mask(row["text"], hybrid(row["text"], pred[0])))


if __name__ == "__main__":
    main()
