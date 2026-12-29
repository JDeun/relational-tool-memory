import unittest

import numpy as np
import rtm_repair_memodaydory_dunewaxwing as m


class TestFilter(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(m.counterexample(), ["9/25", "1", "129/272", "37/80"])

    def test_uniform(self):
        r = np.arange(1.0, 10) / 45
        for h in [0.0, 0.15, 1.0]:
            p, q, u, z = m.forward(np.ones((4, 3, 9)), r, h)
            for a in (p, q, u):
                np.testing.assert_allclose(a, np.tile(r, (3, 1)))
            np.testing.assert_allclose(z, 0, atol=1e-14)

    def test_replacement(self):
        r = np.arange(1.0, 10) / 45
        _, p, _ = m.update(r, np.eye(9), r, 1.0)
        np.testing.assert_allclose(p, np.tile(r, (9, 1)))

    def test_bad(self):
        r = np.ones(9) / 9
        with self.assertRaises(ValueError):
            m.update(r, np.zeros((3, 9)), r, 1.0)

    def test_paths(self):
        r = np.arange(1.0, 10) / 45
        l = np.arange(1.0, 55).reshape(3, 2, 9)
        for x, y in zip(m.forward(l, r, 0.36), m.enumerate_paths(l, r, 0.36)):
            np.testing.assert_allclose(x, y)
