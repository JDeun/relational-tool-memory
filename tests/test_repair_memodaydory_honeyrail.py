import unittest

import numpy as np
import rtm_repair_memodaydory_honeyrail as t


class Shared(unittest.TestCase):
    def test_pair(self):
        r = np.random.default_rng(88704)
        m = t.train(r, n=32)
        o, z = t.w.panel(r, 3, 24)
        p, l = t.decode(m, o)
        for j in p.values():
            v = t.raw(j, l)
            np.testing.assert_allclose(v.sum((2, 3)), 1)
        a = t.plans(p, l)
        self.assertEqual(a["pair"].sum(), a["rotate"].sum())
        result = t.evaluate(m, o, z)
        self.assertEqual(result["policies"]["pair"][2], result["same"]["avg"])

    def test_only_observed(self):
        r = np.random.default_rng(88705)
        o, z = t.w.pool(r, 16)
        rec = t.w.log(o, z, r.random(len(o.x)), 0.0)
        t.fit(o, z._replace(original=None, draw=None, error=None), rec)
