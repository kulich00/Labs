"""Train only on train, choose epoch on valid. Never reads test."""
import argparse
import json
import random
import time
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, BertTokenizerFast, AutoTokenizer
from corpus import CONFIG, ROOT, LABELS, OUT, load
from ner import counts, metrics, decode

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX = CONFIG["max_length"]
BATCH = CONFIG["batch"]


def tokenizer(name):
    path = ROOT / "models/base" / name
    assert (path / "revision").read_text() == CONFIG["models"][name]["revision"]
    if name == "SciBERT":
        return BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    return AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)


def encode(data, tok):
    # Split by whole words. Keep global word indices for decoding across windows.
    windows = []
    for doc, row in enumerate(data):
        words = [row["text"][a:b] for a, b in row["tokens"]]
        pieces = tok(words, is_split_into_words=True, add_special_tokens=False,
                     truncation=False, verbose=False)
        lengths = np.bincount(pieces.word_ids(), minlength=len(words))
        start = 0
        while start < len(words):
            stop, size = start, 2
            while stop < len(words) and size + lengths[stop] <= MAX:
                size += lengths[stop]
                stop += 1
            if stop == start or min(lengths[start:stop]) < 1:
                raise ValueError("Unrepresentable token; manual review required")
            batch = tok(words[start:stop], is_split_into_words=True, padding="max_length",
                        max_length=MAX, return_special_tokens_mask=True)
            indices = [start + w if w is not None and (i == 0 or w != batch.word_ids()[i-1])
                       else -1 for i, w in enumerate(batch.word_ids())]
            labels = [LABELS.index(row["tags"][w]) if w >= 0 else -100 for w in indices]
            assert len(labels) == len(batch.input_ids) == MAX
            assert [w for w in indices if w >= 0] == list(range(start, stop))
            windows.append((doc, indices, batch.input_ids, batch.attention_mask, labels))
            start = stop
    return windows


def batches(windows):
    for i in range(0, len(windows), BATCH):
        chunk = windows[i:i+BATCH]
        yield chunk, [torch.tensor([w[j] for w in chunk], device=DEVICE) for j in (2, 3, 4)]


@torch.inference_mode()
def predict(model, data, windows):
    model.eval()
    tags = [[None] * len(r["tokens"]) for r in data]
    for chunk, (ids, attention, _) in batches(windows):
        output = model(input_ids=ids, attention_mask=attention).logits.argmax(-1).tolist()
        for (doc, positions, *_), pred in zip(chunk, output):
            for w, label in zip(positions, pred):
                if w >= 0:
                    tags[doc][w] = LABELS[label]
    assert all(None not in row for row in tags)
    return [decode(r["tokens"], t) for r, t in zip(data, tags)], tags


def train(name):
    cfg = CONFIG["models"][name]
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tok = tokenizer(name)
    train_data, valid = load("train"), load("valid")
    windows, val = encode(train_data, tok), encode(valid, tok)
    print(name, DEVICE, len(windows), len(val), flush=True)
    model = AutoModelForTokenClassification.from_pretrained(
        ROOT / "models/base" / name, local_files_only=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={s:i for i,s in enumerate(LABELS)}
    ).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                              weight_decay=CONFIG["weight_decay"], foreach=False)
    best = -1
    history = []
    OUT.mkdir(exist_ok=True)
    for epoch in range(1, CONFIG["epochs"]+1):
        start = time.perf_counter()
        random.shuffle(windows)
        model.train()
        losses = []
        for _, (ids, attention, labels) in batches(windows):
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16,
                                enabled=DEVICE == "cuda" and torch.cuda.is_bf16_supported()):
                loss = model(input_ids=ids, attention_mask=attention, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            losses.append(loss.item())
        pred, _ = predict(model, valid, val)
        p, r, f = metrics(*np.sum([counts(x["spans"], y) for x,y in zip(valid,pred)], axis=0))
        entry = dict(epoch=epoch, loss=float(np.mean(losses)), precision=p, recall=r, f1=f,
                     seconds=time.perf_counter()-start)
        print(name, entry, flush=True)
        history.append(entry)
        if f > best:
            best, chosen = f, epoch
            model.save_pretrained(ROOT / "models/best" / name)
        log = dict(name=name, device=torch.cuda.get_device_name() if DEVICE=="cuda" else "CPU",
                   config=CONFIG, train_windows=len(windows), valid_windows=len(val),
                   best_epoch=chosen, history=history)
        (OUT / f"{name}.json").write_text(json.dumps(log,indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG["models"])
    train(parser.parse_args().name)
