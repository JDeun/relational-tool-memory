import unittest

import numpy as np
import rtm_repair_memodaydory_foggyrail as a


class Choice(unittest.TestCase):
    def test_mask(self):
        rng = np.random.default_rng(91199001)
        m, rho = a.t.train(rng)
        v, g, r = a.t.future(rng, a.f.links(rng), 0, 16)
        tab = a.s.table(a.f.kernel(rho), a.h.START)
        j = a.select(m, r, g, v.task, tab)
        self.assertTrue(np.all(j // 2 != r.i // 2))
        full = a.t.execute(v, r, j)
        first = a.e.first(full)
        np.testing.assert_array_equal(j, a.select(m, first, g, v.task, tab))
        np.testing.assert_array_equal(a.read(m, r, g, tab), a.read(m, first, g, tab))
