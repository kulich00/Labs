"""Locked checkpoints, strict evaluation and a separate stress suite."""
from collections import Counter
import json
import numpy as np
import pandas as pd
from transformers import AutoModelForTokenClassification
from corpus import CLASSES, CONFIG, OUT, ROOT, annotate, load
from challenge import probes
from ner import counts, metrics, hybrid, mask, rules
from train import DEVICE, encode, predict, tokenizer


def score(data, outputs, tags, name):
    rows = []
    per_doc = []
    for doc, pred in zip(data, outputs):
        gold = doc["spans"]
        per_doc.append(counts(gold, pred))
    for k in CLASSES:
        triples = [counts([s for s in d["spans"] if s[2] == k],
                          [s for s in pred if s[2] == k]) for d, pred in zip(data, outputs)]
        tp, fp, fn = np.sum(triples, axis=0)
        rows.append([name, k, tp+fn, tp, fp, fn, *metrics(tp, fp, fn)])
    tp, fp, fn = np.sum(per_doc, axis=0)
    macro = np.mean([r[-3:] for r in rows], axis=0)
    acc = np.mean([a == b for doc, t in zip(data, tags) for a,b in zip(doc["tags"], t, strict=True)])
    return rows, [name, tp, fp, fn, *metrics(tp, fp, fn), *macro, acc], np.array(per_doc)


def errors(doc, pred, name, matrix):
    # Match exact spans first, then pair remaining overlaps by descending overlap.
    gold, guess = set(map(tuple, doc["spans"])), set(pred)
    for _, _, kind in gold & guess:
        matrix[kind, kind] += 1
    missed, extra = gold-guess, guess-gold
    overlap = sorted((-(min(g[1], h[1])-max(g[0], h[0])), g, h)
                     for g in missed for h in extra if max(g[0], h[0]) < min(g[1], h[1]))
    pairs = []
    for _, g, h in overlap:
        if g in missed and h in extra:
            missed.remove(g)
            extra.remove(h)
            pairs.append((g, h))
    pairs += [(g, None) for g in sorted(missed)] + [(None, h) for h in sorted(extra)]
    for g, h in pairs:
        matrix[g[2] if g else "∅", h[2] if h else "∅"] += 1
        reason = "FP" if not g else "FN" if not h else (
            "boundary" if g[2] == h[2] else "type" if g[:2] == h[:2] else "type+boundary")
        yield dict(id=doc["id"], model=name, reason=reason, gold=g, predicted=h)


def main():
    test = load("test")
    data = test + probes()
    outputs = {"Regex": [rules(d["text"]) for d in data]}
    tags = {}
    diagnostics = []
    for name in CONFIG["models"]:
        tok = tokenizer(name)
        windows = encode(data, tok)
        model = AutoModelForTokenClassification.from_pretrained(
            ROOT / "models/best" / name, local_files_only=True).to(DEVICE)
        outputs[name], tags[name] = predict(model, data, windows)
        for i, doc in enumerate(data):
            part = [w for w in windows if w[0] == i]
            diagnostics.append([name, doc["id"], len(doc["tokens"]), len(part),
                                sum(sum(w[3])-2 for w in part),
                                sum(w[2].count(tok.unk_token_id) for w in part)])
        del model
    outputs["Hybrid"] = [hybrid(d["text"], p) for d,p in zip(data, outputs["RuBERT"])]
    for name in ("Regex", "Hybrid"):
        tags[name] = [annotate(d["text"], p)[1] for d,p in zip(data, outputs[name])]
    pd.DataFrame(diagnostics, columns=["Model","ID","Words","Windows","Pieces","UNK"]).to_csv(
        OUT/"tokenization.csv", index=False)
    for split, cut in [("test", slice(len(test))), ("challenge", slice(len(test), None))]:
        part = data[cut]
        classes, totals, mistakes = [], [], []
        for name, preds in outputs.items():
            rows, summary, triples = score(part, preds[cut], tags[name][cut], name)
            classes.extend(rows)
            if split == "test":
                # Resample entire template families, with identical draws for all methods.
                groups = np.array([d["group"] for d in part])
                sums = np.array([triples[groups == g].sum(0) for g in np.unique(groups)])
                draw = np.random.default_rng(CONFIG["seed"]).integers(
                    len(sums), size=(CONFIG["bootstrap"], len(sums)))
                tp, fp, fn = sums[draw].sum(1).T
                summary.extend(np.quantile(2*tp / np.maximum(1,2*tp+fp+fn), [.025,.975]))
            totals.append(summary)
            matrix = Counter()
            for doc,pred in zip(part, preds[cut]):
                mistakes.extend(errors(doc, pred, name, matrix))
            keys = CLASSES + ["∅"]
            pd.DataFrame([[matrix[a,b] for b in keys] for a in keys],
                         index=keys, columns=keys).to_csv(OUT/f"{split}-{name}-confusion.csv")
        headers = ["Model","TP","FP","FN","P","R","F1","MacroP","MacroR","MacroF1","TokenAcc"]
        table = pd.DataFrame(totals, columns=headers + (["Low","High"] if split=="test" else []))
        print(split, table.round(4).to_string(index=False))
        table.to_csv(OUT/f"{split}-summary.csv", index=False)
        pd.DataFrame(classes, columns=["Model","Class","Support","TP","FP","FN","P","R","F1"]).to_csv(
            OUT/f"{split}-classes.csv", index=False)
        (OUT/f"{split}-errors.json").write_text(json.dumps(mistakes,ensure_ascii=False,indent=2),"utf8")
        with (OUT/f"{split}-predictions.jsonl").open("w",encoding="utf8") as f:
            for i, doc in enumerate(part):
                obj = dict(id=doc["id"], predictions={k:v[cut][i] for k,v in outputs.items()})
                f.write(json.dumps(obj,ensure_ascii=False)+"\n")
    example = {"before": test[1]["text"], "after": mask(test[1]["text"],outputs["Hybrid"][1])}
    (OUT/"synthetic-example.json").write_text(json.dumps(example,ensure_ascii=False,indent=2),"utf8")


if __name__ == "__main__":
    main()
