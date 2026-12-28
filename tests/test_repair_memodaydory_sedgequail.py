import unittest

import numpy as np
import rtm_repair_memodaydory_sedgequail as a


class Score(unittest.TestCase):
    def test_gate(self):
        rng = np.random.default_rng(122399001)
        y = rng.normal(size=(16, 8))
        t = rng.dirichlet(np.ones(35), 16)
        h = rng.uniform(0.1, 0.9, 16)
        par = {"joint": [0] * 11, "scale": [1] * 8, "offset": [0] * 8}
        np.testing.assert_allclose(a.gate.trust(t, h, np.ones(16), y, par), h)
        self.assertEqual(len(set(a.ARMS)), 14)
