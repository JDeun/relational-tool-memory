import unittest

import numpy as np
import rtm_repair_memodaydory_snowypewee as w


class Planning(unittest.TestCase):
    def test_first(self):
        rng = np.random.default_rng(91799001)
        m, rho = w.t.train(rng)
        v, g, r = w.t.future(rng, w.f.links(rng), 0, 48)
        tab = w.s.table(w.f.kernel(rho), w.s.a.PRIOR)
        x, d = w.plan(m, r, g, v.task, tab)
        y, h = w.plan(m, r._replace(y=-r.y), g, v.task, tab)
        np.testing.assert_array_equal(x["fixed"], y["fixed"])
        np.testing.assert_array_equal(d, h)
        self.assertTrue((x["adaptive"] != y["adaptive"]).any())
