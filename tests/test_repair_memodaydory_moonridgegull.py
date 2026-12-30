import unittest

import numpy as np
import rtm_repair_memodaydory_moonridgegull as c


class Pair(unittest.TestCase):
    def test_joint(self):
        w = np.array([0.75, 0.25])
        x = np.array([[0.4, -0.4]] * 3)
        v = np.array([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        for flag in (False, True):
            pair, alone = c.gains(w, x, x, v, flag)
            c.close(pair, np.full((3, 3), 0.055))
            c.close(alone, np.zeros((3, 3)))

    def test_independent(self):
        seed = 247566001
        models = c.m.fit(seed)
        rows = [
            c.t.collect(seed + 100 * k + off, k, models[k], off >= 70)
            for off in (60, 75)
            for k in (0, 5)
        ]
        beta = c.t.train(rows)[0]["plan"]
        for k in (1, 6):
            x = c.validate(seed + 95 + 100 * k, k, models[k], True, beta)
            self.assertEqual(x["edits"], 1)
            self.assertEqual(x["scores"]["plan"][1:], x["scores"]["plan_direct"][1:])
