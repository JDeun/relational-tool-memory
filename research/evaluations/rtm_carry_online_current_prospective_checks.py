"""Independent trial checks for delay, denial, policy and inference invariants."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_prospective_trial as trial

frozen = trial.seal.frozen


class Trust(unittest.TestCase):
    def test_pair(self):
        base = np.full((1, 9, 64), 0.2)
        verified = np.full((1, 9, 8, 64), 0.7)
        steps = np.array([[1, 5, 8, 16, 23, 31, 47, 62]])
        flips = np.array([[0, 1, 2, 3, 0, 1, 2, 3, 0]])
        choices = np.zeros((8, 1, 9), int)
        choices[:, 0, 3] = 7
        choices[:, 0, 4] = -1
        choices[-1] = -1
        start, wrong, q = frozen.paired(base, verified, steps, flips, choices)
        self.assertEqual(start[0, 0, 4], 64)
        np.testing.assert_array_equal(
            wrong[0, 0, :5], [False, True, False, False, False]
        )
        for k in frozen.PAIRS:
            a, b = (frozen.NAMES.index(name) for name in (k, k + "_wrongOnly"))
            np.testing.assert_array_equal(q[b, 0, 0], 0.2)
            np.testing.assert_array_equal(q[a, 0, 0, :3], 0.2)
            np.testing.assert_array_equal(q[a, 0, 0, 3:], 0.7)
            np.testing.assert_array_equal(q[a, 0, 1], q[b, 0, 1])
            np.testing.assert_array_equal(q[a, 0, 3:5], 0.2)
            np.testing.assert_array_equal(q[b, 0, 2], 0.2)

    def test_bootstrap(self):
        with patch.object(trial.seal, "DRAWS", 100):
            d = trial.draws(217801)
            self.assertEqual(d.shape, (100, 128))
            np.testing.assert_array_equal(d.reshape(100, 4, 32).sum(-1), 32)

    def test_decide(self):
        def row(lo):
            return {
                "confirmation": {"relationOff": {"bounds": [lo, 1]}},
                "gates": {"positive": True},
                "gap": {"brier": {"mean": 1}, "aboveHalf": {"mean": 0}},
            }

        results = {"usual": row(0.1), "shifted": row(0.1)}
        self.assertTrue(all(trial.decide(results).values()))
        results["usual"] = row(0)
        results["shifted"]["gates"]["positive"] = False
        results["shifted"]["gap"]["brier"]["mean"] = 0
        self.assertFalse(any(trial.decide(results).values()))

    def test_scores(self):
        base = np.ones((128, 9, 64))
        steps = np.tile(np.arange(8), (128, 1))
        flips = np.zeros((128, 9), int)
        choices = np.zeros((8, 128, 9), int)
        choices[-1] = -1
        start, _, q = frozen.paired(
            base, np.zeros((128, 9, 8, 64)), steps, flips, choices
        )
        data = {"forecast": q, "start": start, "choices": choices, "flips": flips}
        y = np.zeros((128, 64))
        with patch.object(trial.seal, "DRAWS", 100):
            out = trial.evaluate(
                data, y, y, np.ones(128, bool), np.ones(128, bool), 217801
            )
        self.assertEqual(out["confirmation"]["relationOff"]["mean"], 62 / 64)
        self.assertAlmostEqual(out["net"]["none"]["mean"], (62 - 0.0001) / 64)
        self.assertEqual(out["gap"]["net"]["mean"], 0)
        self.assertFalse(any(out["gates"].values()))
