"""Synthetic interpolation and rounded-state deployment checks."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_aliasgrid_verify as audit


class GridVerify(unittest.TestCase):
    def test_integer_interpolation(self):
        for high, low in ((0, 16), (1, 0), (3, 47), (9, 17)):
            k, left, right = audit.neighbors(38, high, low)
            actual = k + Fraction(right, left + right)
            expected = 38 * (
                Fraction(1, 64) + Fraction(31, 32) * Fraction(high, high + low)
            )
            self.assertEqual(actual, expected)
            self.assertEqual(left + right, 64 * (high + low))

    def test_short_plans(self):
        for grid in (8, 38, 68):
            with patch.object(audit.src.prior, "N", 9):
                want = audit.src.rules(grid)
            got = audit.plans(grid, 9)
            for key in ("next", "buy"):
                np.testing.assert_array_equal(got[key], want[key])
            np.testing.assert_allclose(got["value"], want["value"], rtol=0, atol=1e-14)
            np.testing.assert_array_equal(got["buy"][0, -1], got["buy"][1, -1])
            self.assertTrue((got["value"][0] != got["value"][1]).any())

    def test_both_read_rounded_states(self):
        # Every observation goes to a single deployed node in this synthetic plan.
        plan = audit.plans(8, 3)
        plan["next"].fill(2)
        plan["buy"].fill(False)
        plan["buy"][0, 1:, 2] = True
        plan["buy"][1, 2, 2] = True
        high = np.array([[[True, False, False], [False, True, False]]])
        score = audit.evaluate(plan, high)
        np.testing.assert_allclose(
            score["calls"][:, 0, 0], [(2 + 0.18) / 3, (1 + 0.36) / 3]
        )
        np.testing.assert_allclose(
            score["miss"][:, 0, 0], [0.25 / 3, (0.25 + 0.018) / 3]
        )
        np.testing.assert_allclose(score["risk"], score["miss"] + 0.08 * score["calls"])

    def test_small_replay_and_tampering(self):
        grids = (10, 22)
        high = np.random.default_rng(7050).random((2, 5, 7)) > 0.4
        self.enterContext(patch.object(audit, "GRIDS", grids))
        self.enterContext(patch.object(audit.drift, "schedules", return_value=high))
        policy = {}
        results = []
        for grid in grids:
            with patch.object(audit.src.prior, "N", 7):
                plan = audit.src.rules(grid)
            policy.update({name + str(grid): v for name, v in plan.items()})
            results.append(audit.evaluate(plan, high))
        score = {key: np.stack([r[key] for r in results]) for key in results[0]}
        self.assertEqual(audit.verify(policy, score)["checked"], 40)
        for field in ("next10", "buy22", "value10", "calls", "miss", "risk"):
            array = policy[field] if field in policy else score[field]
            saved = array.flat[0]
            array.flat[0] = 1 - saved if field.startswith("buy") else saved + 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify(policy, score)
            array.flat[0] = saved
