import unittest

import numpy as np
import rtm_repair_memodaydory_greenridgeowl as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(196956001)
        for k in range(8):
            m.trial(196956001 + 100 * k, k, trained, 32)

    def test_law(self):
        (_, law, _), (P, Q) = m.e.scenario(196956071, 4, 0.72, 0.72)
        for x in (law, P, Q):
            np.testing.assert_allclose(x.sum(-1), 1.0)
        self.assertEqual(np.array_equal(P, Q), False)
