import unittest

import numpy as np
from rtm_repair_channelsplit_policy import predict


class Routes(unittest.TestCase):
    def setUp(self):
        self.gram = np.tile(np.eye(4), (16, 4, 1, 1))
        self.route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        self.text = np.ones((4, 128))
        self.text[2:, :10] = -1.0
        self.u = np.ones(128)

    def test_sign(self):
        beta = np.zeros(20)
        beta[4] = -2
        a, b, c, d = predict(self.gram, beta, self.route, self.text, self.u, -self.u)
        np.testing.assert_array_equal(b[0], 0)
        np.testing.assert_array_equal(b[2], -1)
        np.testing.assert_array_equal(a[1], -2.0)
        self.assertEqual(d.sum(), 10)
        self.assertEqual(c[2].sum(), 108)

    def test_changed_fit(self):
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            predict(self.gram, np.zeros(20), self.route, self.text, self.u, self.u)
