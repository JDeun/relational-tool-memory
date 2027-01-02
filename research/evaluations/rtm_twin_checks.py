"""Counterfactual identity, leakage and ambiguity checks for R937–944."""

import unittest

import numpy as np
import rtm_twin_trial as run

paths = run.paths


class TwinTests(unittest.TestCase):
    def test_shared_policy_distinct_ids_and_cause(self):
        for i in range(4):
            data = []
            for v in (937 + i, 941 + i):
                with paths.twins.active(v):
                    paths.provider.select_fixture(795)
                    split = paths.provider.SPLITS[0]
                    data.append(
                        (
                            paths.provider.domain(split),
                            paths.provider.scope_name(split, 0),
                            [paths.provider.faulty_channel(split, g) for g in range(8)],
                        )
                    )
            self.assertEqual(data[0][0], data[1][0])
            self.assertNotEqual(data[0][1], data[1][1])
            self.assertTrue(
                all(a != c for a, c in zip(data[0][2], data[1][2], strict=True))
            )

    def test_disagreement_starts_at_observation(self):
        a = {"steps": [0, 1, 2, 3, 4, 5, 6, 7], "replies": [0] * 8}
        v = paths.divergence(a, a | {"replies": [0, 1, 0, 1, 0, 0, 0, 0]})
        np.testing.assert_array_equal(v, [64, 1, 64, 3, 64, 64, 64, 64])

    def test_unresolved_loss_and_impossible_forecast(self):
        y = np.zeros((4, 2, 32, 64))
        phase = np.zeros_like(y, dtype=int)
        phase[:, 0, :16, 12:20] = 1
        phase[:, 1, :16, 12:20] = 2
        y[:, 0, :16, 12:20] = 1
        pred, cut = {}, {}
        for k, n in (("none", 1), ("all", 1), ("value", 1), ("random", 28)):
            pred[k] = np.full((4, 2, 32, n, 64), 0.5)
            cut[k] = np.full((4, 32, n), 64)
        cut["value"][:, :16, :] = 16
        cut["all"][:, :16, :] = 12
        cut["random"][:, :16, :7] = 12
        r = run.score.calculate(y, phase, pred, cut)
        self.assertEqual(r["byPolicy"]["none"]["lowerBound"], 0.25 * 8 / 64)
        self.assertEqual(r["byPolicy"]["value"]["coverage"], 0.5)
        self.assertEqual(r["byPolicy"]["random"]["coverage"], 0.25)
        self.assertFalse(r["pass"])
        pred["value"][0, 0, 0, 0, 15] = 0.6
        with self.assertRaises(AssertionError):
            run.score.calculate(y, phase, pred, cut)
        pred["value"][0, 0, 0, 0, 15] = 0.5
        y[0, 0, 17, 42] = 1
        with self.assertRaises(AssertionError):
            run.score.calculate(y, phase, pred, cut)
