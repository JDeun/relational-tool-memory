import unittest
from fractions import Fraction as F
from math import prod

import rtm_repair_memodaydory_paprika as p


def sample():
    return {
        "roles": [2, 1, 0, 0, 2, 0, 1],
        "signs": [1, -1, 1, -1, 1, 1, -1],
        "marker": "3/4",
        "rates": ["3/4"] * 7,
        "linked": [["1/8", "7/8"], ["7/8", "1/8"]],
        "port": 1,
    }


class TestPaprika(unittest.TestCase):
    def test_history_factorization(self):
        d = sample()
        for h in p.HIST:
            z = p.initial(d, h)
            s = p.update(d, F(1, 3), h, z)
            self.assertNotEqual(z, s)
            self.assertAlmostEqual(s[3], 0.6 if h[-1] == 1 else 1 / 7)
            w = [
                prod(
                    3 if a == b else 1
                    for a, b in zip(h[:4], (x * y, -y, x, -x), strict=True)
                )
                for x, y in p.f.PAIRS
            ]
            m = p.masses(d, s)
            for k, v in enumerate(w):
                self.assertAlmostEqual(m[0][k], v / sum(w))
                for i in range(1, 13, 2):
                    self.assertAlmostEqual(m[i][k] + m[i + 1][k], m[0][k])

    def test_direction(self):
        d = sample()
        state = [0, 0, 0, 1, 1]
        for t in p.TRUE:
            self.assertEqual(p.conditional(d, state, 1, 1, t), 0.125)
            self.assertEqual(p.conditional(d, state, 1, -1, t), 0.875)
        state[3] = 0
        m = p.masses(d, state)
        self.assertEqual(m[5:7], m[7:9])

    def test_tie(self):
        self.assertEqual(p.pick([3e-13, 8e-13]), 0)
        self.assertEqual(p.pick([1.0, 1.0 + 3e-12]), 1)

    def test_no_input_leak(self):
        d = sample()
        first = p.initial(d, (-1, 1, -1))
        z = p.update(d, p.PRIORS[0], (None, None, None, 1, 1), first)
        self.assertEqual(z, p.update(d, p.PRIORS[0], (-1, 1, -1, 1, 1), first))
        self.assertEqual(len(p.policy(d, z)), 15)
