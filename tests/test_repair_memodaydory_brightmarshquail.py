import unittest

import numpy as np
import rtm_repair_memodaydory_brightmarshquail as h


class TestCompact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = {
            k: h.fit(159856001, k) for k in ("memory", "exact", "deep", "adapter")
        }

    def test_sequence(self):
        for k in h.c.CASES:
            a, b = h.trial(159856200 + k, k, self.trained, 64)
            self.assertLess(b, 2.0e-12)
            self.assertEqual(a["memory"], a["direct"])

    def test_bounds(self):
        cal = self.trained["memory"][3]
        x = h.c.Job(159856350, 512, 1)
        w = h.c.prior(cal, x.flag)
        for t in (-1.0, 0.0, 1.0):
            r = np.full(1024, t)
            i, v = h.compact(x.x, r, w, cal, x.coin)
            terms = np.stack([h.s.O[x.general], h.c.tool(x.x, r)], 1)
            j, u, _ = h.c.plan(terms, w, cal, x.coin)
            np.testing.assert_array_equal(i, j)
            np.testing.assert_allclose(v, u, atol=2.0e-12, rtol=0)

    def test_arms(self):
        self.assertEqual(len(set(h.schedule())), 48)
        for a in h.ARMS:
            self.assertIn(h.name(a), self.trained)

    def test_time(self):
        for j, key in enumerate(h.ARMS):
            job = h.c.Job(159856450 + j, 64, 1)
            r = h.exercise(job, h.prepare(self.trained[h.name(key)], key), key)
            self.assertEqual(len(r[0]), 8)
