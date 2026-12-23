from collections import Counter
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from corpus import CONFIG, CLASSES, OUT, LABELS, annotate, generate, load
from ner import counts, decode, hybrid, mask, metrics, rules
from train import encode, tokenizer


class TestNER(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = [row for part in ["train","valid","test"] for row in load(part)]

    def test_corpus(self):
        self.assertEqual(self.docs, json.loads(json.dumps(generate())))
        self.assertGreaterEqual(sum(not d["spans"] for d in self.docs), 30)
        self.assertGreaterEqual(sum(bool(d["spans"]) for d in self.docs), 120)
        owners = {}
        frequency = Counter()
        for d in self.docs:
            frequency.update(s[2] for s in d["spans"])
            self.assertEqual(owners.setdefault(d["group"], d["split"]), d["split"])
        self.assertTrue(all(frequency[c] >= 25 for c in CLASSES))

    def test_offsets_and_bio(self):
        for d in self.docs:
            text = d["text"]
            tokens, tags = annotate(text, d["spans"])
            self.assertEqual(len(tags), len(tokens))
            self.assertEqual(decode(tokens, tags), list(map(tuple, d["spans"])))
            self.assertEqual(tags, d["tags"])
        text = "Ёж: А.\nБ. Тестов, контроль"
        self.assertEqual(text[4:16], "А.\nБ. Тестов")
        for bad in [[(-1, 4, "ИМЯ")], [(0, 2, "ИМЯ"), (0, 2, "ИМЯ")], [(0, 90, "ИМЯ")]]:
            with self.assertRaises(AssertionError):
                annotate(text, bad)

    def test_subwords(self):
        for model in CONFIG["models"]:
            tok = tokenizer(model)
            windows = encode(self.docs, tok)
            self.assertGreater(len(windows), len(self.docs))
            seen = [[] for _ in self.docs]
            for doc, positions, ids, attention, labels in windows:
                self.assertEqual(len(labels), len(ids))
                self.assertEqual(len(labels), CONFIG["max_length"])
                for word, idx, active, label in zip(positions, ids, attention, labels, strict=True):
                    if not active or idx in (tok.cls_token_id, tok.sep_token_id) or word < 0:
                        self.assertEqual(label, -100)
                    else:
                        self.assertEqual(LABELS[label], self.docs[doc]["tags"][word])
                        seen[doc].append(word)
            for doc, words in zip(self.docs, seen):
                self.assertEqual(words, list(range(len(doc["tokens"]))))

    def test_metrics(self):
        a,b,c = (0,4,"ИМЯ"),(5,9,"ДАТА"),(10,12,"МЕСТО")
        self.assertEqual(counts([a,b], [a,c]), (1,1,1))
        self.assertEqual(counts([a], [(0,3,"ИМЯ")]), (0,1,1))
        self.assertEqual(counts([a], [(0,4,"МЕСТО")]), (0,1,1))
        self.assertEqual(metrics(1,1,1), (0.5,0.5,0.5))
        self.assertEqual(metrics(0,0,0), (0,0,0))

    def test_mask(self):
        text = "До УЧ-00042, затем a@example.org!"
        spans = rules(text)
        self.assertEqual(mask(text, spans[::-1]), "До [ИДЕНТИФИКАТОР], затем [ПОЧТА]!")
        self.assertEqual(mask(text, []), text)
        self.assertEqual(mask(text, hybrid(text, [(4,8,"ИМЯ")])), mask(text, spans))
        self.assertNotIn("УЧ-00042", mask(text, spans))
        with self.assertRaises(ValueError):
            mask(text, [(-1,4,"ИМЯ")])

    def test_evaluation(self):
        import csv
        with (OUT/"test-summary.csv").open() as f:
            saved = {r["Model"]: r for r in csv.DictReader(f)}
        pred = [json.loads(l) for l in (OUT/"test-predictions.jsonl").read_text("utf8").splitlines()]
        for name, row in saved.items():
            total = [0,0,0]
            for d, p in zip(load("test"), pred, strict=True):
                self.assertEqual(d["id"], p["id"])
                total = [i+j for i,j in zip(total, counts(d["spans"], p["predictions"][name]))]
            self.assertEqual(total, [int(row[k]) for k in ("TP","FP","FN")])
            self.assertAlmostEqual(metrics(*total)[2], float(row["F1"]))
