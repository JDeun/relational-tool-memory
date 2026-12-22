"""R8017–8019. Check distribution guarantees directly against R8015 outcomes."""

import unittest

import numpy as np
from test_repair_memofield_results import get
from test_repair_memofixedmix_results import same


class WitnessShiftResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.budget = get(8015)
        cls.policy = get(8017)
        cls.score = get(8018)
        cls.audit = get(8019)

    def test_criteria_and_uniform(self):
        np.testing.assert_array_equal(self.policy["pairs"], [[0, 2], [5, 2], [0, 1]])
        limits = self.policy["limits"]
        np.testing.assert_array_equal(
            limits, [[-0.002, -0.002, 0.15]] * 2 + [[0.005, 0.005, 0]]
        )
        rates = self.budget["calls"].mean(axis=0)
        accuracy = self.budget["summary"][:, 0]
        uniform = np.array(
            [
                [*(accuracy[:, a] - accuracy[:, b]), rates[b] - rates[a]]
                for a, b in self.policy["pairs"]
            ]
        )
        same(self.score["uniform"], uniform)
        passed = self.score["passUniform"]
        self.assertEqual(passed.dtype, np.dtype(bool))
        np.testing.assert_array_equal(passed, uniform + 1e-12 >= limits)
        np.testing.assert_array_equal(
            passed, [[True] * 3, [True] * 3, [False, False, True]]
        )

    def assert_boundary(self, corners, limit, fraction):
        self.assertTrue(0 <= fraction <= 1)
        start = corners.mean(axis=0)

        def passes(weight):
            return np.all(start + weight * (corners - start) >= limit - 1e-12)

        # A zero in a failed comparison is a sentinel. Even the uniform
        # distribution fails, so it would be incorrect to certify zero shift.
        if not passes(0):
            self.assertEqual(fraction, 0)
            return
        self.assertTrue(passes(fraction))
        if fraction < 1:
            self.assertFalse(passes(min(1, fraction + 1e-7)))

    def test_safety_at_every_corner(self):
        for key in ("low", "high", "radius"):
            self.assertEqual(self.score[key].shape, (3, 3, 3))
            same(self.score[key], self.audit[key])
        same(self.score["safeRadius"], self.score["radius"].min(axis=2))
        g = self.budget["groups"][:, :, :, 0]
        calls = self.budget["calls"]
        for row, (a, b) in enumerate(self.policy["pairs"]):
            limits = self.policy["limits"][row]
            gain = g[..., a] - g[..., b]
            saved = np.broadcast_to(calls[:, b] - calls[:, a], (16, 4))
            cells = np.dstack((gain[0], gain[1], saved))
            scenarios = cells.mean(0), cells.mean(1), cells.reshape(64, 3)
            for axis, corners in enumerate(scenarios):
                with self.subTest(pair=row, scenario=axis):
                    same(corners.mean(0), self.score["uniform"][row])
                    same(corners.min(0), self.score["low"][row, axis])
                    same(corners.max(0), self.score["high"][row, axis])
                    for metric, limit in enumerate(limits):
                        self.assert_boundary(
                            corners[:, metric],
                            limit,
                            self.score["radius"][row, axis, metric],
                        )
                    self.assert_boundary(
                        corners, limits, self.score["safeRadius"][row, axis]
                    )
