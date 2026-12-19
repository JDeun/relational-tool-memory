import unittest

import numpy as np
import rtm_carry_online_current_pool_withhold_release as gate


class Release(unittest.TestCase):
    def test_observation_without_action(self):
        a = np.array([[[0.8, 0.4, 0.7, 1.0, 0.2, 0.1]]])
        valid = np.array([[[True, True, True, False, True, True]]])
        x = gate.release(a, valid, np.array([[2, 3]]))
        np.testing.assert_array_equal(x, [[[0.8, 0.8, 0.7, 1.0, 0.2, 0.2]]])

    def test_limits(self):
        rnd = np.random.default_rng(281301)
        a = rnd.random((3, 9, 64))
        valid = rnd.random(a.shape) < 0.4
        for steps, truth in (
            (np.empty((3, 0)), gate.old.irreversible(a, valid)),
            (np.tile(np.arange(64), (3, 1)), a),
        ):
            np.testing.assert_array_equal(gate.release(a, valid, steps), truth)

    def test_future_does_not_change_earlier_predictions(self):
        rnd = np.random.default_rng(281302)
        a = rnd.random((2, 9, 64))
        valid = a > 0.1
        first = np.array([[0, 8, 32], [4, 16, 33]])
        other = np.array([[0, 8, 52], [4, 16, 61]])
        p = gate.release(a, valid, first)
        a[..., 32:] = 0.0
        np.testing.assert_array_equal(
            p[..., :32], gate.release(a, valid, other)[..., :32]
        )


if __name__ == "__main__":
    unittest.main()
