import csv
import hashlib
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from src.inspect_ppe import IMAGES, ROOT, draw_errors, predict


class TestPPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ROOT / "configs/ppe.yaml"
        cls.data = yaml.safe_load(cls.config.read_text())
        with (ROOT / "data/split.csv").open(encoding="utf-8-sig") as file:
            cls.rows = list(csv.DictReader(file))
        cls.image = next(IMAGES.glob("-3766-*.jpg"))

    def test_yaml_and_files(self):
        self.assertEqual(self.data["nc"], len(set(self.data["names"])))
        for key, split in [("train", "train"), ("val", "valid"), ("test", "test")]:
            directory = (self.config.parent / self.data[key]).resolve()
            self.assertTrue(directory.is_dir())
            expected = {r["Image"] for r in self.rows if r["Split"] == split}
            self.assertTrue(expected)
            self.assertEqual(expected, {p.name for p in directory.glob("*.jpg")})
            for name in expected:
                with Image.open(directory / name) as im:
                    im.load()
                    self.assertEqual(im.size, (640, 640))

    def test_labels(self):
        for row in self.rows:
            path = ROOT / "data/prepared" / row["Split"] / "labels" / Path(row["Image"]).with_suffix(".txt")
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), int(row["Objects"]), path)
            for line in lines:
                idx, *box = line.split()
                self.assertIn(int(idx), range(self.data["nc"]))
                x, y, w, h = map(float, box)
                self.assertTrue(0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1, path)

    def test_split(self):
        owners = {}
        self.assertEqual(len(self.rows), 196)
        for row in self.rows:
            path = ROOT / "data/prepared" / row["Split"] / "images" / row["Image"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["Hash"])
            for key in ["Group", "Hash", "Image"]:
                self.assertTrue(row[key])
                self.assertEqual(owners.setdefault((key, row[key]), row["Split"]), row["Split"])

    def test_visualization(self):
        with Image.open(self.image) as original:
            self.assertEqual(draw_errors(self.image).size, original.size)

    def test_inference(self):
        result = predict(self.image)
        self.assertIsInstance(result, list)
        self.assertTrue(result)
        for obj in result:
            self.assertEqual(set(obj), {"label", "confidence", "xyxy"})
            self.assertIn(obj["label"], self.data["names"])
            self.assertTrue(0 <= obj["confidence"] <= 1)
            x, y, u, v = obj["xyxy"]
            self.assertTrue(0 <= x < u <= 640 and 0 <= y < v <= 640)

    def test_onnx(self):
        import onnx
        onnx.checker.check_model(str(ROOT / "reports/onnx/E1.onnx"))
        values = np.genfromtxt(ROOT / "reports/onnx/comparison.csv", names=True, delimiter=",")
        self.assertEqual(len(values), 96)
        self.assertLess(values["BoxPxMax"].max(), 0.01)
        self.assertLess(values["ScoreMax"].max(), 1e-4)
