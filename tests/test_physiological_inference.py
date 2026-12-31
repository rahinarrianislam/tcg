"""Regression tests for physiological Transformer inference."""

import unittest

import numpy as np
import torch

from experiments.unified_transformer import physiological_inference as m


class PhysiologicalInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_qrs_attention(self):
        head = m.QRSAttention()

        x = torch.randn(8, 12, 2)

        with torch.inference_mode():
            shift = head(x)

        self.assertEqual(tuple(shift.shape), (8, 71))
        self.assertTrue(torch.isfinite(shift).all())

    def test_atrial_conservation(self):
        head = m.AtrialAttention()

        for p in head.parameters():
            torch.nn.init.normal_(p, std=.15)

        x = torch.randn(8, 12, 8, 2)
        x[..., 1] = (x[..., 1] > 0).float()

        with torch.inference_mode():
            shift, terms = head(x)

        self.assertEqual(tuple(terms.shape), (8, 4, 96))

        torch.testing.assert_close(
            shift, terms.sum(-1), atol=0, rtol=0
        )

    def test_temporal_conservation(self):
        head = m.temporal.architecture(torch)()

        for p in head.parameters():
            torch.nn.init.normal_(p, std=.15)

        x = torch.randn(8, 5, 2)
        x[..., 1] = (x[..., 1] > 0).float()

        with torch.inference_mode():
            shift, terms = head(x)

        self.assertEqual(tuple(terms.shape), (8, 4, 5))

        torch.testing.assert_close(
            shift, terms.sum(-1), atol=0, rtol=0
        )

    def test_missingness(self):
        x = torch.tensor(
            [[1., float("nan"), -1.]],
            dtype=torch.float64,
        )

        center = torch.zeros(3, dtype=torch.float64)
        scale = torch.ones(3, dtype=torch.float64)

        result = m.condition(x, center, scale)

        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[0, 1, 0].item(), 0.)
        self.assertEqual(result[0, 1, 1].item(), 1.)

    def test_invalid_normalization(self):
        with self.assertRaises(ValueError):
            m.condition(
                torch.zeros(2, 5),
                torch.zeros(5),
                torch.zeros(5),
            )

    def test_stage_composition(self):
        parent = torch.rand(4096, dtype=torch.float64)
        acute = torch.rand(4096, dtype=torch.float64)

        a = parent * acute
        b = parent * (1-acute)

        torch.testing.assert_close(
            a + b, parent, atol=1e-14, rtol=0
        )

        self.assertTrue((a <= parent).all())
        self.assertTrue((b <= parent).all())

    def test_padding(self):
        rows = []

        for n in (1, 5, 13, 33):
            rows.append((
                np.ones((n, 12, 40), np.float32),
                np.ones((n, 12), np.float32),
                np.zeros((12, 2), np.float32),
                np.zeros((12, 8), np.float64),
                np.zeros(5, np.float64),
            ))

        x, time, pad, qrs, afib, stach = m.collate(rows)

        self.assertEqual(tuple(x.shape), (4, 33, 12, 40))
        self.assertEqual(tuple(time.shape), (4, 33, 12))

        self.assertEqual(
            (~pad).sum(1).tolist(),
            [1, 5, 13, 33],
        )

        self.assertTrue((x[pad] == 0).all())
        self.assertTrue((time[pad] == 0).all())

    def test_atrial_equations(self):
        m.atrial.tests()


if __name__ == "__main__":
    unittest.main()
