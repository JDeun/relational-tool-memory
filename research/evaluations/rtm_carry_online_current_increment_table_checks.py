"""R3124. Check table shrinkage, empty cells, shared weights and strict wins."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_table_score as test


class Table(unittest.TestCase):
    def test_fit(self):
        a = np.array([-1.0, 0.0, 0.4, 4.0])
        q = np.array([1.0, 0.0, 0.5, 1.0])
        x = test.train.fit(a, q, 1 / 16)
        self.assertEqual(x[1], 1.0)
        self.assertEqual(x[0], 0.0)
        self.assertEqual(x[3], 1.0)
        grid = np.linspace(0, 1, 10001)[:, None]

        def loss(v):
            return q * v * v - a * v + (1 - v) ** 2 / 16

        self.assertTrue((loss(x) <= loss(grid) + 1e-14).all())
        self.assertTrue((test.train.fit(a, q, 1.0) >= x).all())

    def test_ties(self):
        rows = {}
        for i in range(4):
            for label in ("all", "matchedReturn"):
                x = dict.fromkeys(test.NAMES, 0.0)
                x.update({k + "-original": 0.0 for k in test.NAMES})
                rows[f"{i}/{label}"] = x
        n = test.frozen.CANDIDATES[0]
        rows["0/all"][n] = 0.001
        rows["1/all"][n + "-original"] = 0.1
        rows["2/matchedReturn"][n] = -0.1
        result = test.compare(rows)[n]
        self.assertEqual(result["wins"], [1] * 5)
        self.assertEqual(result["allWins"], 1)
        self.assertEqual(result["losses"], ["1/all"])
        self.assertEqual(result["failures"], ["2/matchedReturn"])


if __name__ == "__main__":
    unittest.main()
