import unittest

import numpy as np
import rtm_repair_memofieldaudit_policy as p


class History(unittest.TestCase):
    def test_integer_boundary(self):
        self.assertEqual(p.threshold(np.array(1.0), 12)[0], 12)
        self.assertEqual(p.threshold(np.array(1.0), 12)[2], 10)
        self.assertEqual(p.threshold(np.array(0.0), 12)[12], 6)

    def test_distribution(self):
        x = p.policy({"margins": np.ones((2, 64, 2, 2, 3))})["accept"]
        self.assertEqual(x.shape, (2, 64, 2, 2, 3, 2, 5, 8))
        np.testing.assert_allclose(
            x[..., 0, :, 0],
            (p.QUALITY[None, None, None, None, None, :] / 20) ** 12
            * np.ones_like(x[..., 0, :, 0]),
        )
        np.testing.assert_array_equal(x[..., 1, 2, 3], 1)
        np.testing.assert_array_equal(x[..., 5], x[..., ::-1, 0])
