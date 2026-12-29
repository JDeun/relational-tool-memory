import unittest

import numpy as np
import rtm_repair_memodaydory_sparrowhillauk as h


class Replay(unittest.TestCase):
    def test_fit(self):
        _coef, model = h.c.fit(173556001)
        for m in model[1:]:
            np.testing.assert_array_equal(h.unpack(h.pack(m)).kernel, m.kernel)

    def test_restore(self):
        trained = h.c.fit(173556002)
        for k in range(8):
            data, err = h.trial(173556011 + k, k, trained, 24)
            self.assertLess(err, 2e-12)
            self.assertEqual(data["direct"], data["memory"])
            self.assertEqual(data["external"][6][1], 2 * 48 * h.g.SIZES[k // 2] * 8)

    def test_clock(self):
        self.assertEqual(len(set(h.schedule())), 48)
        trained = h.c.fit(173556101)
        for arm in h.ARMS:
            out = h.exercise(h.g.job(173556102, 1, 32), trained, arm)
            self.assertEqual(len(out[0]), 8)
