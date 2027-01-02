import unittest

import numpy as np
import rtm_repair_memodaydory_ambergrovetern as m


class TestPolicy(unittest.TestCase):
    def test_optimal(self):
        p = np.linspace(0.02, 0.98, 13)
        for k in (0, 1, 4, 8):
            y, n, r, c = 0.8, 0.97, 0.74, 0.001
            delta = np.linspace(0.0, 0.56, 13)
            cap, gain = m.policy(p, r, np.full_like(p, k), y, n, delta, c)
            for a, b, t, w in zip(p, delta, cap, gain, strict=True):

                def reward(x, b=b, y=y, n=n):
                    return max(0.0, (y * x + n * (1 - x)) * (1 + b) - 1)

                scores = []
                for j in range(k + 1):
                    prob = a * (1 - ((1 - r) / r) ** j)
                    fee = c * sum(1 - a + a * ((1 - r) / r) ** i for i in range(j))
                    scores.append(
                        prob * reward(1)
                        + (1 - prob) * reward((a - prob) / (1 - prob))
                        - fee
                    )
                self.assertAlmostEqual(scores[t], max(scores))
                self.assertAlmostEqual(max(scores) - scores[0], w)

    def test_trial(self):
        z = 205556001
        trained = m.a.c.fit(z + 50)
        for k in (0, 2, 5, 7):
            m.trial(z + 100 * k, k, trained, 48)
