import unittest

import numpy as np
import rtm_repair_memodaydory_cloudspoonbill as h


class Trust(unittest.TestCase):
    def test_odds(self):
        p = np.array([0.1, 0.2, 0.4, 0.3])
        np.testing.assert_allclose(h.decode(h.encode(p)), p)
        np.testing.assert_allclose(h.decode(np.zeros(3)), np.ones(4) / 4)
        q = h.next_odds(h.encode(p), (np.array([1.0, 2.0, 1.0, 2.0]), p, 0.2))
        np.testing.assert_allclose(
            h.decode(q), 0.8 * np.array([0.1, 0.4, 0.4, 0.6]) / 1.5 + 0.2 * p
        )

    def test_fit(self):
        w = h.fit_weights(np.array([[1.0, 1.0, 1.0, 3.0]] * 6))
        self.assertGreater(w[3], 0.25)
        self.assertTrue(np.all(w > 0))
        self.assertAlmostEqual(w.sum(), 1.0)

    def test_restore(self):
        start = np.array([0.55, 0.25, 0.1, 0.1])
        r = h.next_odds(np.array([0.1, -1.0, 1.0]), (np.ones(4), start, 1.0))
        np.testing.assert_allclose(h.decode(r), start)
        self.assertEqual(h.world.paths()[0], (23, 28, 32))
