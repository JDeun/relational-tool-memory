import unittest

import numpy as np
import rtm_repair_memodaydory_swanbird as s


class Two(unittest.TestCase):
    def test_gradient(self):
        p = np.array([0.3, 0.7, 0.51, 0.82, 0.3, 0.5, 0.2])
        freq = np.arange(4096).reshape(64, 64) / 8386560
        _, grad = s.score(p, freq)
        for i, h in enumerate(1.0e-6 * np.eye(7)):
            self.assertAlmostEqual(
                grad[i],
                (s.score(p + h, freq)[0] - s.score(p - h, freq)[0]) / 2.0e-6,
                places=6,
            )

    def test_total(self):
        p = np.array([0.5, 0.7, 0.75, 0.5, 0.3, 0.4, 0.3])
        v = s.exact(p)
        self.assertAlmostEqual(v[0].sum(), 1.0)
        self.assertTrue(np.array_equal(s.rule(p)[0], s.rule(p)[0][:, ::-1]))
        np.testing.assert_allclose(
            v[1], s.exact(p[[2, 3, 0, 1, 4, 5, 6]])[2].T, atol=1.0e-12
        )
