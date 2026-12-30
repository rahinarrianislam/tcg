"""Verify weighted metrics against explicit patient resampling."""

import unittest

import numpy as np

from experiments.commercial_benchmarks import matched_statistics as stats


class TestStatistics(unittest.TestCase):

    def test_patient_weights_and_ties(self):
        y = np.tile(np.arange(5), 4)
        patients = np.repeat(np.arange(10), 2)

        # Duplicate one patient and omit another.
        counts = np.array([2, 0, 1, 1, 1, 1, 1, 1, 1, 1])
        weights = counts[patients]

        # Expand the sampled patients into rows for the independent reference calculation.
        indices = np.repeat(
            np.arange(len(y)),
            weights,
        )

        rng = np.random.default_rng(42)
        scores = {}

        for name in stats.MODELS:
            # Discrete values deliberately introduce tied scores.
            x = rng.integers(1, 5, size=(len(y), 5))
            scores[name] = x / x.sum(axis=1, keepdims=True)

        plans = stats.ranking_plans(y, scores)

        encoded = [
            5 * y + p.argmax(axis=1)
            for p in scores.values()
        ]

        calculated = np.column_stack([
            stats.weighted_auroc(weights, plans),
            stats.weighted_classification(weights, encoded),
        ])

        metrics = [
            "macro_auroc",
            "macro_f1",
            "balanced_acc",
            "accuracy",
        ]

        for row, p in zip(
            calculated,
            scores.values(),
            strict=True,
        ):
            reference = stats.overall_metrics(
                y[indices],
                p[indices],
            )

            np.testing.assert_allclose(
                row,
                [reference[key] for key in metrics],
                atol=1e-12,
                rtol=0,
            )

        with self.assertRaises(ValueError):
            stats.weighted_auroc(
                (y != 0).astype(int),
                plans,
            )
