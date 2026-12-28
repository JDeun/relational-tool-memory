import unittest

import numpy as np
import rtm_repair_memodaydory_greenprion as t


class Hidden(unittest.TestCase):
    def test_pair(self):
        rng = np.random.default_rng(88105)
        x, y = t.draw_panel(rng, 0, 8, shots=0)
        p, _ = t.infer(x)
        np.testing.assert_allclose(p["full"], p["relation"])
        self.assertTrue((x[-1] == -1).all())
        t.infer(t.extra(x, y[0]))
        self.assertTrue((x[-1] == -1).all())

    def test_turn(self):
        p = np.array([[0.7, 0.1, 0.1, 0.1]])
        np.testing.assert_allclose(t.given(p, np.array([[1, 0, 0, 0]]))[1], 1 / 22)
