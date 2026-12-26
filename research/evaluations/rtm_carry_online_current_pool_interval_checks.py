"""R2670. Synthetic checks for intervals and numerical slack."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_interval as run


class Feasibility(unittest.TestCase):
    def test_interior_and_touch(self):
        x = run.GRID
        row = run.profile((x - 0.5) ** 2 - 0.0625)
        np.testing.assert_allclose(row["exact"], [0.25, 0.75], atol=1e-13, rtol=0)
        self.assertEqual(row["argmin"], 0.5)
        touch = run.profile((x - 0.5) ** 2)
        self.assertAlmostEqual(touch["exact"][0], 0.5)
        self.assertAlmostEqual(touch["exact"][1], 0.5)

    def test_constant_and_slack(self):
        x = np.ones(5)
        self.assertIsNone(run.profile(x)["relaxed"])
        self.assertEqual(run.profile(-x)["exact"], [0, 1])
        row = run.profile(x * run.TOL * 0.5)
        self.assertIsNone(row["exact"])
        self.assertEqual(row["relaxed"], [0, 1])

    def test_linear_and_intersection(self):
        x = run.GRID
        a = run.profile(0.25 - x)
        b = run.profile(x - 0.75)
        self.assertEqual(run.summary({"a": a, "b": b})["exact"], [0.25, 0.75])
        self.assertIsNone(run.intersect([[0, 0.25], [0.5, 1]]))
        self.assertIsNone(run.intersect([None, [0, 1]]))

    def test_check_grid(self):
        with self.assertRaises(AssertionError):
            run.profile([0, 1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
