import unittest

import numpy as np
import rtm_carry_online_current_pool_withhold_evidence_score as policy


class Decision(unittest.TestCase):
    def test_direction(self):
        steps = np.array([[0, 2, 3, 4, 5]])
        v = np.zeros((1, 2, 6, 4))
        active = np.ones((1, 2, 6), bool)
        active[:, :, 0] = False
        v[:, :, 2:6, :] = np.array(
            [
                [0.3, 0.3, 0.3, 0.5],
                [0.1, 0.6, 0.3, 0.6],
                [0.5, 0.1, 0.3, 0.5],
                [0.3 - 5e-13, 0.3 + 5e-13, 0.3, 0.5],
            ]
        )
        yes, no, _ = policy.decisions(v, steps, active)
        np.testing.assert_array_equal(np.where(yes)[-1], [3, 3])
        np.testing.assert_array_equal(np.where(no)[-1], [4, 4])

    def test_nested(self):
        rng = np.random.default_rng(282101)
        a = rng.random((16, 9, 64))
        valid = rng.random(a.shape) > 0.5
        mask = rng.random(a.shape) < 0.4
        lower = policy.release(a, valid, mask)
        upper = policy.release(a, valid, mask & (rng.random(a.shape) < 0.5))
        self.assertTrue((a <= lower).all() and (lower <= upper).all())
        np.testing.assert_array_equal(
            policy.release(a, valid, np.zeros_like(mask)),
            policy.old.old.irreversible(a, valid),
        )
        np.testing.assert_array_equal(policy.release(a, valid, np.ones_like(mask)), a)

    def test_staggered(self):
        a = np.array([[[0.4, 1.0, 0.5, 0.2], [0.6, 1.0, 0.3, 0.2]]])
        val = np.ones_like(a, dtype=bool)
        obs = np.zeros_like(val)
        obs[0, 0, -2] = True
        obs[0, 1, -1] = True
        np.testing.assert_array_equal(
            policy.release(a, val, obs), [[[0.4, 1.0, 0.5, 0.5], [0.6, 1.0, 1.0, 0.2]]]
        )


if __name__ == "__main__":
    unittest.main()
