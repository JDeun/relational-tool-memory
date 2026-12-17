"""Test fixed prefixes, response isolation and last permitted recheck positions."""

import unittest

import numpy as np
import rtm_trust_reroute as route


class Reroute(unittest.TestCase):
    def test_last_slots(self):
        rng = np.random.default_rng(130801)
        h = np.full((2, 64), 0.05)
        first, prior = rng.dirichlet(np.ones(5), 2)
        rows = []
        for i in range(64):
            base = rng.uniform(0.02, 0.1, (5, 4))
            obs = base.copy()
            if i % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, base, 1, None if i % 2 else 1))
        args = (first, prior, rows, 0.05)
        prices = {"active": np.full((32, 9), 2.0)}
        for budget in (7, 8):
            last = 62 if budget == 7 else 60
            expected = [2, 6] + list(range(last - 8, last + 1, 2))
            for answer in (0, 1):
                augmented = route.choice.add(args, 6, answer)

                def trial(change, steps=expected, data=augmented, total=budget):
                    calls = []

                    def read(t):
                        self.assertEqual(t, steps[len(calls)])
                        calls.append(t)
                        return int(t >= change)

                    _, out = route.select(data, h, {2, 6}, 6, total, read, prices)
                    self.assertEqual(calls, steps)
                    return out

                x = trial(64)
                y = trial(last)
                np.testing.assert_array_equal(x[:last], y[:last])
                self.assertGreater(abs(x[last] - y[last]).max(), 1e-8)
