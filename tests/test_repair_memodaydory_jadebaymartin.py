import unittest

import numpy as np
import rtm_repair_memodaydory_jadebaymartin as t


class Skip(unittest.TestCase):
    def test_gap(self):
        p = np.array([[0.7, 0.2, 0.1], [0.6, 0.4, 0]])
        self.assertAlmostEqual(t.gap(p)[0], 0.14)

    def test_lex(self):
        v = np.array([[0.5 - 0.75e-12, 0.5 + 0.75e-12], [0.6, 0.4]])
        names = np.array([[0, 1], [0, 1]])
        self.assertEqual(t.g.winner(names, v)[0], 0)
        v[1] = [0.7, 0.3]
        self.assertEqual(t.g.winner(names, v)[0], 1)

    def test_runs(self):
        trained = t.c.fit(177156001)
        params = t.i.calibrate(177156001, trained, 64)
        for k in range(8):
            t.trial(177156101 + k, k, trained, params, 64)
