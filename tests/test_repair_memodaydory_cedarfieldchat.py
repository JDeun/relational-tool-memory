import unittest

import numpy as np
import rtm_repair_memodaydory_cedarfieldchat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(190156001)
        for k in range(8):
            m.trial(190156001 + 100 * k, k, trained, 32)

    def test_complement(self):
        r = np.full(2, 0.5)
        p = np.full((2, 3, 3), 1 / 3)
        np.testing.assert_allclose(
            m.late_value((r, p, np.ones_like(p)), np.ones(2, bool), 0.3), [0.15]
        )
