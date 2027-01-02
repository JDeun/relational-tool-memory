import unittest

import numpy as np
import rtm_repair_dualcheck_data as data
import rtm_repair_dualcheck_policy as policy


class CheckTest(unittest.TestCase):
    def test_limits(self):
        h = np.full((1, 24), 2, dtype=np.uint8)
        full, w = policy.learn(h, 0)
        np.testing.assert_array_equal(full[:, 0], full[:, 1])
        np.testing.assert_array_equal(w[:, 0], 1)
        prior, w = policy.learn(h, 1)
        np.testing.assert_array_equal(prior[:, 0], 0.25)
        np.testing.assert_array_equal(w[:, -1], 1)
        np.testing.assert_allclose(full[0, 2], [0.5 / 6, 0.5 / 6, 4.5 / 6, 0.5 / 6])

    def test_probe_is_response_contingent(self):
        d = np.broadcast_to(np.array([0.4, 0.1, 0.1, 0.4]), (2, 4, 24, 64, 4, 4))
        p = np.zeros((2, 6, 48))
        p[:, 0] = 1
        sel = policy.choose(d, p, np.arange(48) // 2)
        np.testing.assert_array_equal(sel["select"][:, :, :, 0], 0)
        np.testing.assert_array_equal(sel["select"][:, :, :, 1:], 1)
        np.testing.assert_array_equal(sel["other"][..., 0], 0)
        np.testing.assert_array_equal(sel["other"][..., 1], 1)
        np.testing.assert_array_equal(sel["skip"], 0)

    def test_no_leak(self):
        start, end = data.simulate(0)
        self.assertEqual(start.shape, (24, 64, 25))
        np.testing.assert_array_equal(end[0, ..., :24], end[1, ..., :24])
        np.testing.assert_array_equal(end[0, ..., 20:], end[3, ..., 20:])
        for k, n in enumerate((0, 1, 7, 6)):
            np.testing.assert_array_equal((end[k] != end[0]).sum(-1), n)
        for i in range(4):
            self.assertEqual(
                tuple(data.bits(np.array(i, dtype=np.uint8))), (i // 2, i % 2)
            )

    def test_bad_observations(self):
        for h in (np.ones(12, int), np.full(24, 4), np.full(24, -1)):
            with self.assertRaises(ValueError):
                policy.learn(h)
