import unittest

import numpy as np
import rtm_repair_memodaydory_baygodwit as t


class Marginals(unittest.TestCase):
    def test_alias(self):
        self.assertEqual(t.counter()[1], [[40, 50], [40, 50]])

    def test_initial(self):
        x = np.ones((3, 2, 2, 2, 4)) / 8
        w, _ = t.initial(x, np.array([0, 1]), np.array([0, 0]))
        np.testing.assert_allclose(w, np.ones(3) / 3)
