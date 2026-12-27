import unittest

import numpy as np
import rtm_repair_memodaydory_ploverbird as p


class Price(unittest.TestCase):
    def test_known_rate(self):
        ask, _ = p.choose(np.eye(4))
        self.assertFalse(ask.any())

    def test_single(self):
        v = p.analyze(np.eye(4)[:1], True)
        np.testing.assert_allclose(v["stop"][:, 0], v["select"][:, 0])
