"""Synthetic regression checks for the H6 HYP experiment."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_curve,
)

from experiments.representation import h6_hyp as h


class TestH6(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_checkpoint_fallback_only_scores_calibration(self):
        ids = np.arange(17082)
        pid = ids+1000
        cal = ids >= 14953

        y = np.zeros((len(ids), 5))
        e = np.ones_like(y, dtype=bool)

        observed = []

        def fake_infer(seed, x, offsets, rows):
            np.testing.assert_array_equal(
                rows, ids[cal]
            )

            observed.append(seed)

            return np.full(
                (6, len(rows), 5),
                seed/100.,
            )

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            screen = directory/"prior.npz"
            dev = directory/"development.npz"

            np.savez(
                screen,
                ecg_id=ids[cal],
                patient_id=pid[cal],
                actual=y[cal],
                eligible=e[cal],
                classes=h.CLASSES,
                configs=h.CONFIGS,
                frozen=np.full(
                    (6, cal.sum(), 5), .42
                ),
            )

            np.savez(
                dev,
                offsets=np.arange(
                    len(ids)+1
                )*192709//len(ids),
            )

            stub = SimpleNamespace(
                SOURCE=h.ORIGINAL,
                infer=fake_infer,
                u2=SimpleNamespace(
                    SOURCE=h.SSL.parent,
                    load_frozen=lambda seed:
                        SimpleNamespace(eval=lambda: seed),
                ),
            )

            key = (
                "experiments.representation."
                "u3_cross_lead_distillation"
            )

            original_load = np.load

            def load(path, **kwargs):
                if path == h.ORIGINAL:
                    return np.broadcast_to(
                        np.float32(0),
                        (192709, 12, 40),
                    )

                return original_load(path, **kwargs)

            with (
                patch("builtins.print"),
                patch.dict(sys.modules, {key: stub}),
                patch(key, stub, create=True),
                patch.object(h, "SCREEN", screen),
                patch.object(h, "DEV", dev),
                patch.object(h.np, "load", load),
            ):
                result = h.frozen_calibration(
                    ids, pid, y, e, cal
                )

            self.assertEqual(
                observed, list(range(42, 47))
            )

            self.assertEqual(
                list(result), ["all12"]
            )

            np.testing.assert_allclose(
                result["all12"], .44
            )

    def test_tied_threshold_and_budget(self):
        for n in (1, 49, 50, 51, 100, 1482):
            v = np.arange(n, dtype=float)

            self.assertEqual(
                (v >= h.cutoff(v)).sum(),
                n // 50,
            )

        v = np.r_[np.zeros(97), .7, .7, .9]

        self.assertEqual(
            (v >= h.cutoff(v)).sum(), 1
        )

        with self.assertRaises(ValueError):
            h.cutoff([np.nan])

    def test_masked_is_not_negative_or_isolated(self):
        y = np.zeros((6, 5))

        y[:5, 1] = 1
        y[1, 2] = y[2, 4] = 1

        e = np.ones_like(y, bool)

        e[3, 4] = False
        e[4, 1] = False
        e[5, 2] = False

        g = h.groups(y, e)

        expected = dict(
            overall=[0, 1, 2, 3, 5],
            absent=[0, 1, 5],
            present=[2],
            isolated=[0],
        )

        for k, rows in expected.items():
            np.testing.assert_array_equal(
                np.flatnonzero(g[k]), rows
            )

    def test_beat_stream_permuted_ids_and_missing_leads(self):
        x = self.rng.standard_normal(
            (5, 12, 40)
        ).astype(np.float32)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(h, "BEATS", 5),
        ):
            p = Path(folder)/"features.npz"

            np.savez_compressed(
                p,
                ecg_id=[20, 10],
                offsets=[0, 2, 5],
                features=x,
            )

            f = h.features(
                np.array([10, 20]), p
            )

            np.testing.assert_array_equal(
                f[0], h.summary(x[2:])
            )

            np.testing.assert_array_equal(
                f[1], h.summary(x[:2])
            )

            with self.assertRaises(AssertionError):
                h.features(
                    np.array([10, 30]), p
                )

            x[:, 1:] += 7
            x[:, :, 24:34] -= 2
            x[:, :, 37:] += 1

            changed = np.stack([
                h.summary(x[2:]),
                h.summary(x[:2]),
            ])

            np.testing.assert_array_equal(
                h.view(f, "I"),
                h.view(changed, "I"),
            )

            self.assertFalse(
                np.array_equal(
                    h.view(f, "II"),
                    h.view(changed, "II"),
                )
            )

    def test_mixture_and_persisted_weights(self):
        x = self.rng.normal(size=(640, 15))

        y = (
            self.rng.uniform(size=(640, 5)) < .4
        ).astype(float)

        e = np.ones_like(y, bool)

        p = self.rng.uniform(size=(240, 5))

        models, cuts = h.fit(
            x[:400], y[:400], e[:400],
            x[400:], y[400:], e[400:], p,
        )

        for gate, expert in [
            (0, "absent"),
            (1, "present"),
        ]:
            q = p.copy()
            q[:, h.S] = gate

            z = h.design(
                models,
                x[400:],
                q,
                "conditional",
            )

            np.testing.assert_allclose(
                z[:, 1],
                h.apply(models[expert], x[400:]),
                atol=1e-10,
            )

        pred = h.predict(
            models, x[400:], p
        )

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"head.npz"

            np.savez_compressed(file, **models)

            with np.load(
                file, allow_pickle=False
            ) as saved:
                restored = h.predict(
                    saved, x[400:], p
                )

        for arm in h.ARMS:
            np.testing.assert_array_equal(
                restored[arm], pred[arm]
            )

            np.testing.assert_array_equal(
                pred[arm][:, [0, 2, 3, 4]],
                p[:, [0, 2, 3, 4]],
            )

            neg = pred[arm][
                y[400:, h.H] == 0, h.H
            ]

            self.assertLessEqual(
                (neg >= cuts[arm]).sum(),
                len(neg)//50,
            )

    def test_rank_metrics_against_expanded_patient_samples(self):
        y = self.rng.uniform(size=400) < .3

        p = self.rng.integers(
            0, 60, size=400
        )/60.

        pid = np.repeat(np.arange(200), 2)

        counts = self.rng.multinomial(
            200,
            np.full(200, .005),
            size=100,
        )

        weights = counts[:, pid]

        ap, sensitivity = h.rank_plan(
            y, p
        )(weights)

        for i, w in enumerate(weights):
            idx = np.repeat(
                np.arange(len(pid)), w
            )

            fpr, tpr, _ = roc_curve(
                y[idx],
                p[idx],
                drop_intermediate=False,
            )

            self.assertAlmostEqual(
                ap[i],
                average_precision_score(
                    y[idx], p[idx]
                ),
            )

            self.assertAlmostEqual(
                sensitivity[i],
                tpr[fpr <= .02].max(),
            )

            self.assertAlmostEqual(
                sensitivity[i],
                np.mean(
                    p[idx][y[idx]]
                    >= h.cutoff(p[idx][~y[idx]])
                ),
            )

    def test_clustered_contrast_and_no_automatic_promotion(self):
        pid = np.repeat(np.arange(300), 2)

        y = (
            self.rng.uniform(
                size=(len(pid), 5)
            ) < .25
        ).astype(int)

        e = np.ones_like(y, bool)

        scores = {
            k: self.rng.random(y.shape)
            for k in h.ARMS
        }

        cuts = {k: .7 for k in scores}

        stats, draws = h.bootstrap(
            y, e, pid, scores, cuts,
            draws=100,
        )

        table = h.evaluate(
            y, e, scores, cuts
        )

        self.assertEqual(
            draws.shape, (100, 27)
        )

        w = np.random.default_rng(
            h.SEED
        ).multinomial(
            300, np.full(300, 1/300)
        )

        idx = np.repeat(
            np.arange(len(pid)),
            w[pid],
        )

        def ap(arm):
            return average_precision_score(
                y[idx, 1],
                scores[arm][idx, 1],
            )

        self.assertAlmostEqual(
            draws[0, 0],
            ap("conditional")-ap("base"),
        )

        self.assertFalse(
            h.decision(
                table, stats
            ).advance_to_independent_test.any()
        )

        stats.loc[:, ["delta", "lower"]] = .001

        table.loc[
            table.group == "overall",
            "specificity",
        ] = .98

        self.assertTrue(
            h.decision(
                table, stats
            ).advance_to_independent_test.all()
        )

        stats.loc[
            stats.metric == "fixed_spec_absent",
            "delta",
        ] = -.001

        self.assertFalse(
            h.decision(
                table, stats
            ).advance_to_independent_test.any()
        )


if __name__ == "__main__":
    unittest.main()
