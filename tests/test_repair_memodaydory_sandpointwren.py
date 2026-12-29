import unittest

import numpy as np
import rtm_repair_memodaydory_sandpointwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(200356001 + 50)
        for k in range(8):
            m.trial(200356001 + 100 * k, k, trained, 32)

    def test_group_sizes(self):
        R, F, L, bank = m.segmented(200356001, 0)
        self.assertEqual(len(m.b.w.rows(R)), 8)
        np.testing.assert_allclose(L.sum(-1), 1)
        self.assertEqual(len(bank(True, 6)(F.reshape(-1, 6)[:8], m.b.w.rows(R))), 8)
