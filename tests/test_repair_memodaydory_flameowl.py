import unittest

import numpy as np
import rtm_repair_memodaydory_flameowl as f


class Hazard(unittest.TestCase):
    def test_exact(self):
        D = {f.b.INIT: np.ones((1, 6)) / 6}
        y = [1, 0, 0, 1]
        for t, ((u, a), i) in enumerate(zip(f.b.PAIRS, y, strict=True)):
            if t:
                D, _p = f.advance(D, "split", np.array([[0.2, 0.9]]))
            D = f.update(D, np.array([[u, a, i]]))
        for (key, j), v in f.b.short(y).items():
            self.assertAlmostEqual(D[key][0, j], float(v))

    def test_all(self):
        d = f.study([422, 429])
        self.assertEqual(len(d["split"][0]), 4)
        self.assertEqual(d["half"][0][1][0], 3)
