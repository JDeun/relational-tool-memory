import unittest

import numpy as np
import rtm_repair_memodaydory_frostmornlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(197356001)
        for k in range(8):
            m.trial(197356001 + 100 * k, k, trained, 32)

    def test_law(self):
        (_, law, _), (P, Q) = m.e.scenario(197356071, 4, 0.5, 0.5)
        for x in (law, P, Q):
            np.testing.assert_allclose(x.sum(-1), 1.0)
        self.assertEqual(np.array_equal(P, Q), True)
