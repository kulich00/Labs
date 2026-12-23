from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]


class TestFishGrow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fish = pd.read_csv(ROOT / "data/fish_participant.csv")

        cls.split = pd.read_csv(
            ROOT / "data/split.csv",
            index_col="index"
        )

        cls.model = joblib.load(ROOT / "models/best_model.joblib")

        cls.test = cls.fish.loc[cls.split["split"] == "test"]
        cls.X_test = cls.test.drop(columns="Weight")

    def test_split(self):
        train = self.split[self.split["split"] == "train"]
        test = self.split[self.split["split"] == "test"]

        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertTrue(set(train["group"]).isdisjoint(test["group"]))

    def test_unknown_species(self):
        sample = self.X_test.iloc[[0]].copy()
        sample["Species"] = "Unknown"

        prediction = self.model.predict(sample)

        self.assertEqual(len(prediction), 1)
        self.assertTrue(np.isfinite(prediction).all())

    def test_predictions(self):
        predictions = self.model.predict(self.X_test)

        self.assertEqual(len(predictions), len(self.X_test))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions > 0).all())

    def test_metrics(self):
        actual = np.array([100, 200, 300])
        predicted = np.array([110, 180, 330])

        self.assertAlmostEqual(
            mean_squared_error(actual, predicted),
            1400 / 3
        )

        self.assertAlmostEqual(
            mean_absolute_error(actual, predicted),
            20
        )

        self.assertAlmostEqual(
            r2_score(actual, predicted),
            0.93
        )

    def test_saved_model(self):
        saved = pd.read_csv(
            ROOT / "reports" / "predictions" / "E2_test.csv",
            index_col="index"
        )

        predictions = self.model.predict(self.X_test)

        np.testing.assert_allclose(
            predictions,
            saved.loc[self.X_test.index, "Prediction"],
            rtol=1e-10,
            atol=1e-10
        )