"""Independent finite decision problems, without tool records."""

import unittest

import numpy as np
from rtm_repair_memodaydory_cover_plan import Cover, revised
from rtm_repair_memodaydory_cover_run import comparison, follow, plans


class SmallCovers(unittest.TestCase):
    def test_solve(self):
        rng = np.random.default_rng(2411)
        for n in range(1, 9):
            for k in range(1, 6):
                p = rng.integers(2, size=(n, k))
                y = rng.integers(2, size=(n, 2))
                size, path, fixed = Cover(p, y).solve()
                result = plans(
                    {"toy_size": size, "toy_sequence": path, "toy_fixed": fixed},
                    p,
                    y,
                    "toy",
                )
                if result is not None:
                    self.assertLessEqual(result["adaptive"], result["fixed"])

    def test_truth_and_identity(self):
        p = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1]])
        self.assertEqual(Cover(p, p[:, 1:]).solve()[0].tolist(), [1, 1, 4])
        self.assertEqual(
            Cover(p, np.eye(4, dtype=int)).solve()[0].tolist(), [-1, -1, -1]
        )

    def test_no_oracle(self):
        p = np.array([[0, 0], [1, 1]])
        with self.assertRaises(ValueError):
            follow(p, p, np.array([[0], [1]]))
        with self.assertRaises(ValueError):
            follow(p, p, np.array([[0, 0], [0, 0]]))

    def test_hold(self):
        p = np.array([[0, 1], [1, 1], [0, 0]])
        y = np.array([[0, 1], [0, 1], [1, 1]])
        log = np.array([[[0, 0], [-1, -1]], [[0, 1], [-1, -1]], [[0, 1], [1, 0]]])
        now = revised(p, y, log)
        np.testing.assert_array_equal(now, [[-1, 1], [0, 1], [-1, -1]])
        res = comparison(now, np.zeros_like(now), y)
        self.assertEqual(res["correct"], 3)
        self.assertEqual(res["errorsToHeld"], 2)
        self.assertEqual(res["errorsToCorrect"], 2)
        self.assertEqual(res["wrong"], 0)
