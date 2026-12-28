import unittest

import numpy as np
import rtm_repair_memodaydory_eartheagle as m
import torch


class Mock:
    def layer(self, x, j):
        return x + x * x * 0.01


class Ablate(unittest.TestCase):
    def test_zero(self):
        x = torch.ones(2, 9, 8, dtype=torch.float64)
        a = m.last(Mock(), x, torch.zeros_like(x[:, -1]))
        state = (x[:1, -1], x[0, -1])
        for name in m.MODES:
            s = (state[0].repeat(3 if name.startswith("free") else 1, 1), state[1])
            y = m.score(Mock(), name, s, x, a, x[:, -1, :3] * 0)
            self.assertEqual(bool(y.abs().max()), name in ("free", "tie"))

    def test_mixture(self):
        v = m.law((0.78, 0.61, 0.87, 0.65, 1, 3, 1))
        self.assertTrue(np.array_equal(v[4:], np.array([0.2, 0.6, 0.2])))

    def test_pair(self):
        x = torch.ones(2, 9, 8)
        a = m.last(Mock(), x, torch.zeros_like(x[:, -1]))
        state = (x[:1, -1], x[0, -1])

        def s(z):
            return m.score(Mock(), "tie_pair", state, x, a, z * x[:, -1, :3])

        self.assertTrue(torch.equal(s(1), -s(-1)))
