import unittest

import numpy as np
import rtm_repair_memodaydory_fenchough as h


class Revisions(unittest.TestCase):
    def test_route(self):
        x = np.array([-0.7, 0.1, 0.5])
        a = h.run.Bank(None, (None, np.zeros((16,))), x)
        a.trace[:] = 0.0
        self.assertEqual(a.s.nbytes, 3072)
        self.assertFalse(np.shares_memory(a.s, x))
        self.assertAlmostEqual(x[0], -0.7)

    def test_offsets(self):
        self.assertEqual(h.run.split.paths()[11], (34, 24, 31))
        self.assertIs(h.run.world, h.world)

    def test_additivity(self):
        self.assertEqual(h.contributions([1.0, 2.0, -1.0, 4.0]), (3.0, 0.0))
        self.assertEqual(h.contributions([0.0, 1.0, 0.0, 1.0]), (1.0, 0.0))

    def test_mass(self):
        b = np.array([0.3, 0.1, 0.4, 0.2])
        z = h.move(b, b, 2, 0.02)
        w = h.run.decode(z)
        u = h.run.decode(h.move(b, b, 1, 0.02))
        np.testing.assert_allclose(w, [0.316, 0.1, 0.384, 0.2])
        np.testing.assert_allclose(u, [0.316, 0.084, 0.4, 0.2])
        np.testing.assert_allclose(b, [0.3, 0.1, 0.4, 0.2])

    def test_restart(self):
        par = {"initial": [1.0, 2.0, 3.0]}
        s = h.run.restart(np.full(35, 1 / 35), par)
        self.assertEqual(len(s), 5)
        np.testing.assert_allclose(s[3], par["initial"])
