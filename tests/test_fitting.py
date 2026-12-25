"""Test beat fitting and invalid input handling."""

import unittest

import numpy as np

from preprocessing.tcg_tensor import fit, model


class TestFitting(unittest.TestCase):

    def test_fit(self):
        self.assertEqual(
            (fit.FS, fit.PRE, fit.POST),
            (360, 90, 198),
        )

        x = np.exp(-0.5 * (fit.T_AX / 12) ** 2)
        result = model.fit_10cdf_beat(x)

        self.assertTrue(result["converged"])
        self.assertEqual(result["params"].shape, (31,))

        # Decode the parameters independently of the stored waveform.
        reconstructed = model.model_10cdf(
            fit.T_AX, result["params"]
        )

        self.assertTrue(np.isfinite(reconstructed).all())

        np.testing.assert_allclose(
            reconstructed,
            result["fitted_mV"],
            atol=1e-10,
        )

        # Compute voltage RMSE without the optimizer penalties.
        self.assertAlmostEqual(
            result["rmse_mV"],
            np.sqrt(np.mean((x - reconstructed) ** 2)),
        )

        self.assertLess(result["rmse_mV"], 0.01)

    def test_invalid_input(self):
        invalid = [
            np.zeros(287),
            np.full(288, np.nan),
            np.full(288, np.inf),
        ]

        for x in invalid:
            with self.assertRaises(ValueError):
                model.fit_10cdf_beat(x)
