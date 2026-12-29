import unittest

import numpy as np
import rtm_repair_memodaydory_canyonbrookfinch as h


class Replay(unittest.TestCase):
    def test_parameters(self):
        _coef, model = h.c.fit(171556001)
        for m in model[1:]:
            t = h.unpack(h.pack(m))
            np.testing.assert_array_equal(t.kernel, m.kernel)
            self.assertEqual(t.switch, m.switch)

    def test_restore(self):
        trained = h.c.fit(171556002)
        for k in range(8):
            data, err = h.trial(171556011 + k, k, trained, 32)
            self.assertLess(err, 2e-12)
            self.assertEqual(data["direct"], data["memory"])

    def test_clock(self):
        self.assertEqual(len(set(h.schedule())), 48)
        trained = h.c.fit(171556101)
        for arm in h.ARMS:
            out = h.exercise(h.s.job(171556102, 1, 32), trained, arm)
            self.assertEqual(len(out[0]), 8)
