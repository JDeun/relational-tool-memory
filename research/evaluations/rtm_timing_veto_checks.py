"""Directional shrinkage, causal isolation, and abstention for R1130."""

import unittest

import numpy as np
import rtm_timing_veto as trial


class Veto(unittest.TestCase):
    def test_price_formula(self):
        law = np.broadcast_to(
            np.array([[0.251, 0.249], [0.249, 0.251], [0, 0]]), (2, 5, 3, 2)
        )
        p = np.array([[0.501, 0.502, 0.503, 0.499, 0.488], [0.5] * 5])
        values = trial.proposals(law, p)
        np.testing.assert_allclose(
            values["price"][0][0], [0.5, 0.5, 0.5005, 0.5, 0.495], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(values["veto"][0][0], [0.5, 0.5, 0.503, 0.5, 0.488])
        np.testing.assert_allclose(values["half"][0], (p + 0.5) / 2)
        for a, cost in values.values():
            np.testing.assert_array_equal(a[1], 0.5)
            np.testing.assert_array_equal(cost[1], 0)

    def test_permute_and_future(self):
        rng = np.random.default_rng(1130)
        law = rng.dirichlet(np.ones(6), size=(2, 64)).reshape(2, 64, 3, 2)
        raw = rng.random((2, 64))
        ref = trial.proposals(law, raw)
        subset = trial.proposals(law[:1, :34, ::-1], raw[:1, :34])
        for name in ref:
            for a, b in zip(ref[name], subset[name], strict=True):
                np.testing.assert_allclose(a[:1, :34], b, atol=1e-12, rtol=0)

    def test_direction_and_price(self):
        rng = np.random.default_rng(9305)
        law = rng.dirichlet(np.ones(6), size=(7, 64)).reshape(7, 64, 3, 2)
        raw = rng.random((7, 64))
        p, _, d, _ = trial.trial.info.factors(law)
        out, cost = trial.proposals(law, raw)["price"]
        h = np.maximum(0, (-np.sign(raw - p)[..., None] * d).max(-1))
        x = abs(out - p)
        np.testing.assert_array_equal(x > 0, abs(raw - p) > h)
        self.assertTrue(np.all((out - p) * (raw - p) >= 0))
        self.assertGreaterEqual((x * (2 * abs(raw - p) - x) - cost).min(), -1e-12)
        self.assertTrue(
            np.all(cost.cumsum(-1) <= trial.trial.eps * np.arange(1, 65) + 1e-12)
        )
