import unittest

import numpy as np
from rtm_repair_memodaytrail_fit import fit, lag
from rtm_repair_memodaytrail_policy import freeze


class TrailTest(unittest.TestCase):
    def test_stream_history(self):
        k = np.array([[0, 8, 0], [8, 0, 8]])
        np.testing.assert_allclose(lag(k), [[0, -0.05, 0.11], [0, 0.15, 0.07]])

    def test_current_and_future(self):
        a = np.tile(np.arange(3), (2, 13, 8, 1))
        y = np.ones(a.shape, dtype=np.int8)
        h = np.ones((2, 13, 8, 8), dtype=np.int8)
        params = {"adaptive": np.array([1.0, 1.0, 0.5, 0.75]), "static": np.ones(2)}
        p = freeze(h, a, y, params)
        self.assertEqual(p["asked"].sum(), 2 * 13 * 24)
        y[:, 9, 7, 0] = -1
        q = freeze(h, a, y, params)
        np.testing.assert_array_equal(p["prob"][:, :9], q["prob"][:, :9])
        np.testing.assert_array_equal(p["prob"][:, 9, :, :56], q["prob"][:, 9, :, :56])
        self.assertFalse(np.array_equal(p["prob"][:, 10, 0], q["prob"][:, 10, 0]))
        self.assertFalse(p["drift"][0].any())
        self.assertTrue(p["drift"][1, 0] > 0)

    def test_zero_loss_gradient(self):
        x = np.tile(np.eye(4), (2, 1))
        np.testing.assert_array_equal(fit(x, np.repeat([0, 1], 4)), np.zeros(4))
