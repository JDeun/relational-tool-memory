import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodayknownbound_paths as p
from rtm_repair_memodayknown_verify import optimum
from rtm_repair_memodayknownbound_verify import check


class KnownBound(unittest.TestCase):
    def test_unobserved_agree_and_conflict(self):
        for t, d, c, e in ((0, 0, 0, 0), (2, 1, 6, 4), (4, 3, 4, 0)):
            pair = [p.joint((t, d, c, e), s) for s in (0, 2)]
            self.assertEqual(sum(pair[0][0]), sum(pair[1][0]))
            for j, prob in enumerate((F(13, 64), F(3, 158), F(1, 2))):
                persistence, flip = map(sum, zip(pair[0][j], pair[1][j], strict=True))
                self.assertEqual(flip / (persistence + flip), prob)

    def test_tampered_experiment(self):
        values, actions = optimum()
        rows, mass, gains = zip(*(p.evaluate(k) for k in (-1, 3, 0)), strict=True)
        s = {
            "state": np.array(rows),
            "mass": np.array(mass, dtype=str),
            "gain": np.array(gains, dtype=str),
            "worstLoss": np.array([-min(g) for g in gains], dtype=str),
            "mix": np.asarray(str(F(1, 10) / gains[0][0])),
            "mixedGain": np.array(["1/10", "0", "-1/10"]),
        }
        check(s, values, actions)
        s["mass"][0, 0, 0] = "0"
        with self.assertRaises(AssertionError):
            check(s, values, actions)
