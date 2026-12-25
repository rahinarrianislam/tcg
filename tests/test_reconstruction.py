"""Check R-wave translation and baseline shifts."""

import unittest

import numpy as np

from preprocessing.tcg_tensor import fit, model


class TestReconstruction(unittest.TestCase):

    def test_r_translation_and_baseline(self):
        p = np.zeros(31)
        p[:30].reshape(5, 6)[:, 4:] = 10
        # Activate only the R pair to isolate its timing.
        p[12:18] = [1, 1, -8, 10, 6, 6]

        t = fit.T_AX
        waveform = model.model_10cdf(t, p)

        self.assertGreater(waveform.max(), 0.7)

        # Translate both R components by 5 ms.
        p[14:16] += 5
        p[30] = 0.125

        # Shifting the grid and the component together should leave only the baseline change.
        np.testing.assert_allclose(
            model.model_10cdf(t + 5, p),
            waveform + 0.125,
            atol=1e-12,
        )
