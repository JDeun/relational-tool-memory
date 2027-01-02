"""Verify causal mixture limits and held-trial exclusion."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_return_weight as study


class Return(unittest.TestCase):
    def test_limits(self):
        q = np.array([0.2, 0.3, 0.4])
        p = np.array([0.6, 0.7, 0.8])
        v = study.combine(q, p, np.array([0.0, 1.0, 0.5]), 0.25)
        np.testing.assert_allclose(v, [p, [0.2, 0.7, 0.6], [0.3, 0.4, 0.5], q])
        np.testing.assert_allclose(
            study.combine(q, q, np.ones(3), 0.0), np.broadcast_to(q, (4, 3))
        )

    def test_weights(self):
        x = np.zeros((1, 2, 9, 2, 20))
        x[:, :, 0, 0, 15] = 1
        x[:, :, :, 1, 15] = 0.4
        mask = np.zeros(x.shape[:-1], bool)
        mask[..., 0] = True
        stats = study.moments((x, None, mask))
        np.testing.assert_array_equal(stats, [1.0, 2.0])
        self.assertEqual(study.constant([None, stats, stats, stats, stats], 0), 0.5)
        self.assertEqual(
            study.constant(
                [
                    stats,
                    None,
                    np.array([3.0, 6.0]),
                    np.array([0.0, 1.0]),
                    np.array([0.0, 1.0]),
                ],
                1,
            ),
            0.4,
        )


if __name__ == "__main__":
    unittest.main()
