"""Test diagnostic mapping and cohort isolation."""

import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from preprocessing import tensor_cohort as cohort


class TestCohort(unittest.TestCase):

    def setUp(self):
        # Use isolated temporary fixtures rather than modifying research datasets.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        root = Path(temporary.name)

        self.enterContext(
            patch.object(cohort.model, "DATA", root)
        )

        statements = pd.DataFrame(
            {
                "diagnostic": [1, 1, 0],
                "diagnostic_class": ["MI", "HYP", "CD"],
            },
            index=["A", "B", "X"],
        )

        statements.to_csv(root / "scp_statements.csv")

        self.rows = pd.DataFrame(
            {
                "patient_id": [1, 2, 3, 4],
                "strat_fold": [8, 9, 10, 1],
                "scp_codes": [
                    "{'A': 90}",
                    "{'A': 20, 'B': 90}",
                    "{'B': 60}",
                    "{'X': 90}",
                ],
            },
            index=pd.Index(
                [10, 11, 12, 13],
                name="ecg_id",
            ),
        )

    def test_mapping(self):
        # Verify that partition names follow the expected cohort mapping.
        result = cohort.select_cohort(self.rows)

        self.assertEqual(
            result["split"].tolist(),
            ["train", "validation", "test"],
        )

        self.assertEqual(
            result["label"].tolist(),
            ["MI", "HYP", "HYP"],
        )

    def test_leakage(self):
        # Reuse a training patient in validation under a different ECG ID.
        self.rows.loc[11, "patient_id"] = 1

        with self.assertRaisesRegex(ValueError, "patient"):
            cohort.select_cohort(self.rows)

    def test_duplicate(self):
        # Keep the fold fixed to isolate the duplicate ECG check.
        duplicated = pd.concat(
            [self.rows, self.rows.iloc[:1]]
        )

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cohort.select_cohort(duplicated)
