import unittest

import numpy as np
import rtm_repair_memodaydory_frostedelmgull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(190956001)
        for k in range(8):
            m.trial(190956001 + 100 * k, k, trained, 32)

    def test_gate(self):
        z = np.eye(3)
        np.testing.assert_allclose(m.activate(z, z, z), z / (1 + np.exp(-1)))
