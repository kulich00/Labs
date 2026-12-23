import unittest

import pandas as pd

from src.data_checks import DATA_PATH, check_near_duplicates


class FishAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fish = pd.read_csv(DATA_PATH)

    def test_close_pairs(self):
        pairs = check_near_duplicates(self.fish, threshold=0.02)
        found = list(pairs[["Строка 1", "Строка 2"]].itertuples(index=False, name=None))
        self.assertCountEqual(found, [
            (16, 17), (25, 26), (30, 31), (91, 93),
            (103, 104), (119, 120), (142, 143), (152, 153)
        ])

    def test_identical_dimensions_are_not_identical_rows(self):
        pairs = check_near_duplicates(self.fish, threshold=0)
        self.assertEqual(pairs["Строка 1"].tolist(), [142])
        self.assertEqual(pairs["Строка 2"].tolist(), [143])
        self.assertNotEqual(self.fish.at[142, "Weight"], self.fish.at[143, "Weight"])

    def test_outliers_after_excluding_zero_mass(self):
        weight = self.fish.loc[self.fish.Weight > 0, "Weight"]
        self.assertEqual(len(weight), 158)
        q1, q3 = weight.quantile([0.25, 0.75])
        delta = 1.5 * (q3 - q1)
        iqr = weight[~weight.between(q1 - delta, q3 + delta)]
        deviations = (weight - weight.median()).abs()
        mad = weight[0.6745 * deviations / deviations.median() > 3.5]
        self.assertEqual(iqr.index.tolist(), [142, 143, 144])
        self.assertEqual(mad.index.tolist(), iqr.index.tolist())
