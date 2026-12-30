import unittest

import numpy as np
import rtm_repair_memodaydory_greywatergull as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 217566001
        cls.t = d.c.fit(cls.s + 50)
        cls.coef = d.tune(cls.s, cls.t, "four")

    def test_schedule(self):
        self.assertEqual(len(set(d.schedule())), 48)
        self.assertEqual({t[-1] for t in d.schedule()}, {1, 4})

    def test_replay(self):
        for k in (0, 7):
            v = d.REUSE.copy()
            d.trial(self.s + 100 * k, k, (self.t, self.coef), 64)
            n, m, r, u, _check, _ret = d.REUSE - v
            self.assertEqual((n, m, r + u), (4, 12, 12))

    def test_views(self):
        s = self.s
        R, F, bad, _clean, _ids = d.recent.incident(s, 0)
        log = d.group.Compact(R, F, bad)
        fit = log.fit()
        z = np.zeros(len(F.reshape(-1, 6)))
        table, refs = d.views(R, F, z, fit)
        again, two = d.views(R, F, z, fit, refs[0])
        self.assertIs(refs[0], two[0])
        np.testing.assert_array_equal(table, again)
