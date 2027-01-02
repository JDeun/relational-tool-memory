import unittest

import numpy as np
import rtm_repair_memodaydory_willowfinch as t


class Actions(unittest.TestCase):
    def test_reset(self):
        self.assertEqual(t.intervene(2, 0, [2, 1, 0]), 1)
        self.assertEqual(t.intervene(2, 2, [2, 1, 0]), 0)

    def test_prior(self):
        p = np.array([[0.65, 0.25, 0.1]])
        w = np.ones(6) / 6
        np.testing.assert_allclose(t.predict(p, w), np.full((1, 3), 1 / 3))

    def test_fair(self):
        p = np.array([[0.9, 0.05, 0.05]])
        np.testing.assert_allclose(t.factor(p, 0, 2, 1) + t.factor(p, 0, 2, 0), 1.0)
