"""Regression test against the exact collinear ridge solution."""

import unittest
import numpy as np

from experiments.representation.h8a_solver import (
    basis,fit,TOL,
)


class TestH8Solver(unittest.TestCase):

    def test_collinear_ridge(self):
        rng = np.random.default_rng(42)

        x = (
            rng.normal(size=(200,3))
            @ rng.normal(size=(3,20))
        )

        y = rng.normal(size=(200,2))
        reg = .01

        def objective(w):
            w = w.reshape(20,2)
            r = x@w-y

            return (
                np.sum(r*r)/400 + reg*np.sum(w*w)/2,
                (x.T@r/200 + reg*w).ravel(),
            )

        result = fit(
            objective,x,(),basis(x,reg),"unit"
        )

        expected = np.linalg.solve(
            x.T@x/200 + reg*np.eye(20),
            x.T@y/200,
        )

        np.testing.assert_allclose(
            result.x.reshape(20,2),
            expected,
            atol=1e-4,
        )

        self.assertLessEqual(
            np.max(np.abs(result.jac)),TOL
        )
