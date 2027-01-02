import unittest

import numpy as np
import rtm_repair_memodaydory_shelltern as s


class Budget(unittest.TestCase):
    def test_one(self):
        rng = np.random.default_rng(989746)
        state = rng.dirichlet(np.ones(48), 3).reshape(3, 3, 16)
        coef = np.array([0.72, 0.6])
        for goal in ("cause", "output"):
            val = s.values(state, coef, 1.0, goal)
            for a in range(3):
                x = np.zeros((3, 1, 4, 3))
                x[:, :, 2, a] = 1.0

                def reward(p, goal=goal):
                    if goal == "cause":
                        return p.sum(-1).max(-1)
                    return abs((p @ s.a.SIGN)[:, :, 2] @ s.EFFECT.T).mean(1)

                def calc(h):
                    return reward(state * s.a.likelihood(h, coef)[:, 0])

                expect = (calc(x) + calc(-x)) / 2 - reward(state)
                np.testing.assert_allclose(val[:, 2, a], expect, atol=1.0e-12)

    def test_future(self):
        rng = np.random.default_rng(989747)
        w = s.c.draw(rng, 16)
        param = s.a.params()
        for goal in ("cause", "output"):
            mask = np.where(np.arange(9)[None, :, None] >= 3, -1, 1)
            v = w._replace(source=w.source * mask, sensor=w.sensor * mask)
            seq = [s.policy(z, param, np.ones(8), goal)[:, :4] for z in (w, v)]
            np.testing.assert_array_equal(*seq)
