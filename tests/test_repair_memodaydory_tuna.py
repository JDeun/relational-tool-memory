import unittest

import rtm_repair_memodaydory_tuna as t
import torch


def x(v):
    return torch.tensor(v, dtype=t.DT)


class Test(unittest.TestCase):
    def test_same_mean_different_decision(self):
        z = x(
            [
                [7 / 40, 7 / 80, 91 / 344, 7 / 40, 7 / 80, 0, 1],
                [7 / 40, 7 / 80, 49 / 152, 7 / 40, 7 / 80, 0, 1],
            ]
        )
        r = t.advantage(z, 0.8, 0.39)
        torch.testing.assert_close(r, x([-531 / 34400, 117 / 15200]))

    def test_last(self):
        y = x([[0.1, 0, 0.9, 0.1, 0, 1, 1]])
        self.assertAlmostEqual(float(t.advantage(y, 0.8, 0.2)), 0.15)

    def test_new_history(self):
        indicators = x([[1, 0, -1], [-1, 0, 1]])
        data = t.training(indicators, x([0.25]), 0.5)
        torch.testing.assert_close(data[:, 0], x([0, 0, 0.25, -0.25, 0.125, -0.125]))
        self.assertEqual(data[:, 5].sum(), 2)

    def test_latent_not_used(self):
        env = t.World(821412, 3, 5, (0.25,))
        a = t.play(env, None, None, x([0.1]), 0.6, 0.12, None, "teacher")
        env._y *= -1
        b = t.play(env, None, None, x([0.1]), 0.6, 0.12, None, "teacher")
        torch.testing.assert_close(a, b)

    def test_unpaid(self):
        env = t.World(821413, 5, 4, (0.25,))
        a = t.play(env, None, None, x([0.03, 0.2]), 0.6, 0.12, None, "never")
        self.assertEqual(int(a.scores.count_nonzero()), 0)

    def test_charge(self):
        e = t.World(821414, 4, 6, (0.25,))
        r = t.play(e, None, None, x([0.25]), 0.6, 0.1, None, "always")
        m = t.metrics({"internal": r, "folded": r}, e._y, 0.1)["metrics"]["internal"]
        self.assertAlmostEqual(m["hits"] - m["net"], 2.4)
