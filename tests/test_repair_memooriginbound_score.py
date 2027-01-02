import unittest

import numpy as np
from rtm_repair_memooriginbound_score import events, intervals, risk


class Information(unittest.TestCase):
    def test_events(self):
        a = events()
        self.assertEqual(a.shape, (2, 64))
        np.testing.assert_allclose(a.sum(-1), 1)
        np.testing.assert_allclose(
            a.reshape(2, 4, 4, 4).sum((1, 2)),
            np.tile([9 / 16, 3 / 16, 3 / 16, 1 / 16], (2, 1)),
        )

    def test_zero_without_uncertainty(self):
        np.testing.assert_allclose(
            risk(np.array([[0, 0, 1], [1, 0, 1], [0.4, 0.8, 0.8]])), 0, atol=1e-13
        )

    def test_symmetric(self):
        a = risk(np.array([[0.1, 0, 1], [0.9, 1, 0]]))
        self.assertTrue((a > 0).all())
        np.testing.assert_allclose(a[0], a[1, ::-1])
        with self.assertRaises(ValueError):
            intervals(a)
