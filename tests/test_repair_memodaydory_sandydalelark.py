import unittest

import numpy as np
import rtm_repair_memodaydory_sandydalelark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(202956001 + 50)
        for k in range(8):
            m.trial(202956001 + 100 * k, k, trained, 32)

    def test_corrupt(self):
        r, f, events = m.history(202956016, 0)
        z = m.Archive(r, f, events)
        ids = np.array([0, 1])
        orig = z.events[ids]
        z.revise(ids, np.zeros(2, int), orig, (orig + 2) % r.shape[-1])
        for iv in ([0, 0], [0, 1]):
            ix = np.array(iv)
            with self.assertRaises(ValueError):
                z.revise(ix, np.zeros(2, int), z.events[ix], orig)
        z.revise(ids, np.ones(2, int), z.events[ids], orig)
        np.testing.assert_array_equal(z.events, events.ravel())
        np.testing.assert_array_equal(z.epoch[ids], 2)

    def test_nuisance(self):
        r, f, evt = m.history(202956023, 0)
        z = m.Archive(r, f, evt)
        self.assertLess(np.abs(z.response[:, 1]).max(), 1.0e-12)
