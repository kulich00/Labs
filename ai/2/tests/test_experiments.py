from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_saved_runs(self):
        fish = pd.read_csv(ROOT / "data/fish_participant.csv")
        split = pd.read_csv(ROOT / "data/split.csv", index_col="index")
        summary = pd.read_csv(ROOT / "reports/test_metrics.csv")
        self.assertCountEqual(summary.Experiment, ["E0", "E1", "E1_log1p", "E2", "E3", "E4"])
        self.assertCountEqual(split.index, fish.index)
        for row in summary.itertuples():
            name = row.Experiment
            with self.subTest(experiment=name):
                stem = "best_model" if name == "E2" else name
                run_id = (ROOT / "models" / f"{stem}.run_id").read_text().strip()
                self.assertEqual(row.RunID, run_id)
                for suffix, subset in [("cv", "train"), ("test", "test")]:
                    path = ROOT / "reports/predictions" / f"{name}_{suffix}.csv"
                    results = pd.read_csv(path, index_col="index")
                    self.assertCountEqual(results.index, split.index[split.split == subset])
                    np.testing.assert_allclose(results.Weight, fish.loc[results.index, "Weight"])
                    np.testing.assert_allclose(results.Residual, results.Weight - results.Prediction, atol=1e-10)
                    np.testing.assert_allclose(results.AbsoluteError, results.Residual.abs(), atol=1e-10)
                    if subset == "test":
                        for metric, saved in [(mean_squared_error, row.test_mse),
                                              (mean_absolute_error, row.test_mae),
                                              (r2_score, row.test_r2)]:
                            self.assertAlmostEqual(metric(results.Weight, results.Prediction), saved)
