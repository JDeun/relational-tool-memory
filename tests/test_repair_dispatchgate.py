import unittest

import numpy as np
import rtm_repair_dispatchgate_policy as policy
import rtm_repair_dispatchgate_score as score
import rtm_repair_dispatchgate_verify as check


class DispatchGate(unittest.TestCase):
    def test_order_disagreement_tie_and_common(self):
        p = np.zeros((5, 48, 2))
        p[:, :4] = [[1, 2], [-2, -1], [2, -2], [0, 2]]
        agree, x = policy.decide(p)
        self.assertEqual(agree.sum(), 10)
        signs = check.SIGNS
        for s in (0, 1):
            np.testing.assert_array_equal(x[0, s, 0], signs[:, 0])
            np.testing.assert_array_equal(x[0, s, 1], signs[:, 1])
            for i in (2, 3, 4):
                np.testing.assert_array_equal(x[0, s, i], signs[:, s])
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            policy.decide(p)

    def test_moments_cross_check_nonlinear_choices(self):
        rng = np.random.default_rng(6906)
        x = rng.uniform(size=(17, 21))
        x[:, 10] = 0
        flip = (x + x[::-1, ::-1]) / 2
        choice = rng.choice([-1, 1], size=(2, 5, 2, 48, 4))
        side = rng.integers(2, size=48)
        expected = score.expected(flip, choice, side)
        actual = check.by_moment(choice, side, check.moments(flip))
        np.testing.assert_allclose(expected, actual, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(actual[:, :, :, 0], actual[:, :, :, 3])

    def test_weak_only_without_correction(self):
        m = check.moments(np.zeros((17, 21)))
        np.testing.assert_array_equal(m, np.tile([0.25, 0.25, -0.25, 0.25], (3, 1)))
        x = np.zeros((17, 21))
        x[4, 2] = 1
        with self.assertRaises(AssertionError):
            check.moments(x)
        with self.assertRaises(ValueError):
            check.moments(np.ones((17, 21)))

    def test_leave_out_strict_and_original_control(self):
        masks = np.arange(48)[None, :] // 8 != np.arange(6)[:, None]
        old = {
            "rate": np.full((2, 9, 3, 4, 48), 0.5),
            "mean": np.full((2, 9), 0.5),
            "masks": masks,
        }
        x = np.full((2, 5, 3, 4, 48), 0.5)
        x[:, 0] = 0.52
        x[0, 0] = 0.5
        x[0, 0, :, :, :8] = 0.7
        a = score.screen(x, old)
        np.testing.assert_array_equal(a["unique"], [False, True])
        old["rate"][:, 6] = 0.55
        self.assertFalse(score.screen(x, old)["unique"].any())
