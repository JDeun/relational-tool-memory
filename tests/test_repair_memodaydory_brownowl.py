import unittest

import numpy as np
import rtm_repair_memodaydory_brownowl as b


class Site(unittest.TestCase):
    def test_change(self):
        x = b.split(np.eye(6)[2])
        np.testing.assert_allclose(x.sum(1), [0.5, 0.5])
        self.assertEqual(x[1, 2], 0.0)
        self.assertEqual(x[1, 1], 0.1)

    def test_uniform(self):
        v = np.full(6, 1 / 6)
        np.testing.assert_allclose(b.split(v).sum(0), v)
