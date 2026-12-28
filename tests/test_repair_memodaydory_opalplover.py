import unittest

import numpy as np
import rtm_repair_memodaydory_opalplover as m


class Stream(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(97199001)
        net, rho = m.a.train(rng)
        k = m.b.f.kernel(rho)
        rec, g = m.a.history(rng, m.a.links(rng), 2)
        rows = m.b.e.likelihood(net, k, rec, g)
        p = m.h.unit(rows[0] * m.b.s.a.PRIOR)
        first = m.advance(p, rows[1:24])
        np.testing.assert_array_equal(
            m.advance(first, rows[24:]), m.b.s.trust(net, k, rec, g)
        )
        np.testing.assert_array_equal(m.advance(p, rows[1:24]), first)

    def test_cases(self):
        self.assertEqual(m.PATHS[2], (2, 2))
        self.assertEqual(m.PATHS[8], (2, 1))
