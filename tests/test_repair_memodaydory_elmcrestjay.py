import unittest

import numpy as np
import rtm_repair_memodaydory_elmcrestjay as x


class TestLaws(unittest.TestCase):
    def test_correlations(self):
        for e in (0.2, 0.5):
            diff = 0.0
            for b in (0, 1):
                for d in (0, 1):
                    s = x.start()
                    mass = 1.0
                    for n in range(8):
                        ev = np.ones(2)
                        if n in (5, 7):
                            bit = b if n == 5 else d
                            ev = np.array([1 - e, e])[[bit, 1 - bit]]
                        mass *= x.mode(s) @ ev
                        s = x.step(s, ev, [0] * (n + 1))
                    p = x.types(s)[0]
                    diff += 2 * mass * (p[1] - p[0]) * (1 - 2 * (b ^ d))
            self.assertAlmostEqual(diff, -1444 * (1 - 2 * e) ** 2 / 40625, places=12)
        for b in (0, 1):
            s = x.start()
            for n in range(8):
                ev = (
                    np.ones(2)
                    if n < 5
                    else np.array([0.8, 0.2])[[1, 0] if n == 5 and b else [0, 1]]
                )
                s = x.step(s, ev, [0] * (n + 1))
            self.assertEqual(bool(x.types(s)[0][1] > 0.5), bool(b))

    def test_live(self):
        seed = 256166001
        counts = x.m.train(seed, x.z.Clock)
        for k in (2, 5):
            row = x.validate(seed, k, counts)
            self.assertEqual(row["diag"]["revision"], 3)
            self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])
