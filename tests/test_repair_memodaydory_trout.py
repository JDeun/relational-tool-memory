import unittest

import rtm_repair_memodaydory_trout as t
import torch


def T(x):
    return torch.tensor(x, dtype=t.DT)


class Test(unittest.TestCase):
    def test_uniform(self):
        x = T([[0.5]])
        q = t.full(x, x, T([0.5]), 0.75, 4)
        self.assertAlmostEqual(float(q[0, 1]), 4 * (0.75 - 2 * t.COST))
        self.assertAlmostEqual(float(q[0, 0]), 3 * (0.75 - 2 * t.COST))

    def test_future(self):
        x = T([[0.5]])
        q = t.full(x, x, T([0.0]), 0.4, 2)
        self.assertAlmostEqual(float(q[0, 1]), 0.8 - 2 * t.COST)
        self.assertAlmostEqual(float(q[0, 0]), 0.0)

    def test_pair(self):
        p = T([[0.1, 0.5], [0.1, 0.1]])
        m = T([[0.2, 0.2], [0.1, 0.7]])
        h = T([0.1, 0.375])
        for n in (1, 2):
            v = t.full(p, m, h, 0.65, n)
            torch.testing.assert_close(
                t.compact(p + m, p - m, 1 - 2 * h, 0.65, n), v[:, 1] - v[:, 0]
            )

    def test_adapt(self):
        env = t.Environment(99171, 3, 4, (0.3,))
        h = T([0.02, 0.44])
        a = t.simulate(env, h, 0.61, 2)
        env._z[:, -1] *= -1
        b = t.simulate(env, h, 0.61, 2, "inner")
        self.assertTrue(torch.equal(a.paid, b.paid))
        torch.testing.assert_close(a.scores[:, :-1], b.scores[:, :-1])

    def test_unknown(self):
        env = t.Environment(99172, 4, 3, (0.2,))
        a = t.simulate(env, T([0.18]), 0.83, 1, "never")
        self.assertTrue((a.scores == 0).all())
        self.assertTrue((a.trace == 0).all())

    def test_last(self):
        x = T([[0.9]])
        y = 1 - x
        q = t.full(x, y, T([0.3]), 0.6, 1)
        self.assertAlmostEqual(float(q[0, 1] - q[0, 0]), -2 * t.COST)
