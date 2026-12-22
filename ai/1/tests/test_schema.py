import unittest

import pandas as pd

from src.data_checks import DATA_PATH, NUMERIC_SCHEMA, schema_violations


class FishSchemaTests(unittest.TestCase):
    def setUp(self):
        self.fish = pd.read_csv(DATA_PATH)

    def test_source_has_only_known_zero(self):
        errors = schema_violations(self.fish)
        self.assertEqual(self.fish.at[40, "Weight"], 0)
        self.assertTrue(errors.at[40, "Weight"])
        self.assertEqual(errors.sum().sum(), 1)

    def test_source_ranges(self):
        valid = self.fish.drop(index=40)
        for field, (unit, low, high) in NUMERIC_SCHEMA.items():
            with self.subTest(field=field, unit=unit):
                self.assertEqual((valid[field].min(), valid[field].max()), (low, high))

    def test_kilograms_instead_of_grams(self):
        converted = self.fish.drop(index=40).copy()
        converted["Weight"] /= 1000
        self.assertTrue(schema_violations(converted)["Weight"].all())

    def test_millimetres_instead_of_centimetres(self):
        converted = self.fish.copy()
        converted["Length3"] *= 10
        self.assertTrue(schema_violations(converted)["Length3"].all())

    def test_single_value_outside_range(self):
        self.fish.at[0, "Weight"] = 1650.1
        self.assertTrue(schema_violations(self.fish).at[0, "Weight"])

    def test_missing_field(self):
        with self.assertRaises(ValueError):
            schema_violations(self.fish.drop(columns="Width"))
