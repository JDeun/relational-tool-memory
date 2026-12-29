import unittest

import numpy as np
import rtm_repair_memodaydory_redmapleowl as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(192356001)
        for k in range(8):
            m.trial(192356001 + 100 * k, k, trained, 32)

    def test_best(self):
        a = np.array([[[0.5, 0.5], [0.5, 0.5]], [[0.75, 0.25], [0.25, 0.75]]])
        self.assertEqual(m.best(0.6, a, [True, True]), 1)
        self.assertEqual(m.best(0.6, a, [True, False]), 0)
