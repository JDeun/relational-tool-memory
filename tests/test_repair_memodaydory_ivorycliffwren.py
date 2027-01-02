import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ivorycliffwren as a


class Routing(unittest.TestCase):
    def test_ridge(self):
        x = np.arange(160).reshape(16, 10) ** 2
        x[:, 0] = 1
        y = np.arange(16) % 3
        u, s, w = a.learn(x, y)
        z = (x - u) / s
        np.testing.assert_allclose(
            w[1:],
            z.T @ np.linalg.solve(z @ z.T + 16 * np.eye(16), y - y.mean()),
            atol=1e-13,
        )
        self.assertEqual(w[0], y.mean())
        policy = (np.zeros(10), np.ones(10), np.r_[0, np.ones(5), np.zeros(5)])
        self.assertEqual(
            [
                a.choose(policy, np.ones(10), k)[0]
                for k in ("memory", "mean", "opposite")
            ],
            [True, False, False],
        )

    def test_preselect(self):
        seed = 231956001
        for high in (False, True):
            policy = (np.zeros(10), np.ones(10), np.r_[float(high), np.zeros(10)])
            with patch.object(a, "execute", wraps=a.execute) as fun:
                a.collect(seed, 0, "memory", policy, np.array([0.3, 0.6]))
                self.assertEqual(fun.call_count, 1)
                self.assertEqual(fun.call_args.args[-1], "four" if high else "fixed")

    def test_recover(self):
        seed = 231956002
        fitted = a.train(seed)
        self.assertEqual(len(fitted["quality"]), 16)
        model = a.unpack(fitted["params"])
        for k in (0, 7):
            row = a.trial(seed + 100 * k, k, 64, model)
            self.assertEqual(row["changes"]["expanded"], [0] * 8)

    def test_allocations(self):
        for m in range(9):
            rows = []
            for i in range(8):
                rows.append(
                    {
                        "paths": {
                            "fixed": [0, 0, 0, [1, 2, 1]],
                            "four": [0, 0, 0, [i % 3, 4 - i % 4, 1 + i % 2]],
                            "memory": [int(i < m)],
                        }
                    }
                )
            result = a.allocation(rows)
            self.assertEqual(result[0], m)
            self.assertEqual(result[1], [1, 8, 28, 56, 70, 56, 28, 8, 1][m])
