"""Test lead ordering and tensor serialization."""

import unittest

from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from preprocessing import tcg_tensor as tcg


class TestTensor(unittest.TestCase):

    def test_archive(self):
        records = pd.DataFrame(
            {"filename_hr": ["fixture"]},
            index=[7],
        )

        # Unequal impulses expose a lead permutation even if the archive shape is correct.
        signal = np.zeros((900, 3))
        signal[300] = [3, 1, 2]

        header = {
            "fs": 360,
            "sig_name": ["V5", "II", "V1"],
        }

        calls = []

        def fake_fit(beat):
            calls.append(beat.copy())

            return {
                "params": np.arange(31) + 100 * len(calls),
                "rmse_mV": 0.01,
                "converged": True,
            }

        with (
            TemporaryDirectory() as directory,
            chdir(directory),
            patch.object(
                tcg.wfdb,
                "rdsamp",
                return_value=(signal, header),
            ),
            patch.object(
                tcg.processing,
                "xqrs_detect",
                return_value=[1, 300, 600, 890],
            ),
            patch.object(
                tcg.model,
                "fit_10cdf_beat",
                side_effect=fake_fit,
            ),
        ):
            tcg.build_tensor(7, metadata=records)

            with np.load(
                "tcg_tensor_7.npz",
                allow_pickle=False,
            ) as saved:
                self.assertEqual(
                    tuple(saved["leads"]),
                    ("II", "V1", "V5"),
                )

                self.assertEqual(
                    tuple(saved["fields"]),
                    ("weight_mV", "midpoint_ms", "spread_ms"),
                )

                self.assertEqual(
                    tuple(saved["components"]),
                    tuple(
                        wave + sign
                        for wave in "PQRST"
                        for sign in "+-"
                    ),
                )

                np.testing.assert_array_equal(
                    saved["qrs_samples"],
                    [300, 600],
                )

                self.assertEqual(
                    saved["tensor"].shape,
                    (3, 10, 3, 2),
                )

                for beat in range(2):
                    for lead in range(3):
                        offset = 100 * (3 * beat + lead + 1)

                        # Reconstruct the expected component order independently of the writer.
                        expected = (
                            np.arange(30)
                            .reshape(5, 3, 2)
                            .transpose(0, 2, 1)
                            .reshape(10, 3)
                        )

                        np.testing.assert_array_equal(
                            saved["tensor"][lead, :, :, beat],
                            expected + offset,
                        )

                        self.assertEqual(
                            saved["baseline_mV"][lead, beat],
                            offset + 30,
                        )

        self.assertEqual(len(calls), 6)
        self.assertGreater(calls[0][90], 0.1)

        # Verify that reordered source leads were handled correctly.
        for i in (1, 2):
            np.testing.assert_allclose(
                calls[i],
                (i + 1) * calls[0],
                atol=1e-9,
            )
