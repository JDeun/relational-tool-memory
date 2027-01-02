import unittest

import numpy as np
import rtm_repair_softread_policy as p


class Soft(unittest.TestCase):
    def test_ignorance_and_visible(self):
        q = np.full((4, 16), 0.5)
        w = np.broadcast_to(np.arange(4)[None, :, None, None, None, None], p.PATH)
        r = np.ones((4, 2, 2, 16), int)
        args = q, np.arange(17) / 16, r
        a = p.beliefs(*args, np.zeros_like(w), w)
        np.testing.assert_allclose(np.take_along_axis(a, w[..., None], -1), 0.7)
        r[:, 1] *= -1
        np.testing.assert_array_equal(p.beliefs(*args, np.zeros_like(w), w), a)
        b = p.beliefs(*args, np.ones_like(w), w)
        r[:, 1] *= -1
        c = p.beliefs(*args, np.ones_like(w), w)
        np.testing.assert_array_equal(b[:, :, 0], c[:, :, 0])
        self.assertFalse(np.array_equal(b[:, :, 1], c[:, :, 1]))

    def test_point_mass(self):
        state = np.zeros(p.PATH, dtype=int)
        prob = np.eye(4)[state]
        delta = np.zeros((4, 128))
        delta[0] = np.tile([-1, 0, 0.75, 0], 32)
        obs = (
            np.arange(128) % 16,
            prob,
            state,
            np.stack([delta, -delta]),
            np.zeros(128),
            delta,
            delta * 0,
        )
        votes = p.branch_votes(*obs)
        np.testing.assert_array_equal(votes[..., 0], votes[..., 4])
        np.testing.assert_array_equal(votes[..., 3], votes[..., 0])
        np.testing.assert_array_equal(votes[..., 1], -votes[..., 0])
        np.testing.assert_array_equal(votes[..., 5 + 18], votes[..., 1])
        np.testing.assert_array_equal(votes[..., 5 + 81 + 18], votes[..., 1])
        prob[..., 0] = 0.8
        with self.assertRaises(ValueError):
            p.branch_votes(*obs)
