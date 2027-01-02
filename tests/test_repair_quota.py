import unittest

import numpy as np
import rtm_repair_quota_verify as v


class Quota(unittest.TestCase):
    def test_conditional_rates(self):
        r = np.zeros((2, 14))
        r[:, 9] = 0.25
        r[:, :9] = 0.25 * 0.1 + 0.75 * 0.2
        r[:, 8] = 0.25 * 0.1 + 0.75 * 0.5
        r[0, 4] += 0.045
        r[0, 10] = 0.075
        r[0, 11] = 0.06
        z = v.detail.score(r)
        np.testing.assert_allclose(z["unassisted"][:, 0], 0.8)
        np.testing.assert_allclose(z["disagree"][0, 0], 0.1)
        np.testing.assert_allclose(z["winrate"][0, 0], 0.8)
        self.assertFalse(z["defined"][1, 0])

    def test_known_choices(self):
        choice = np.zeros((9, 2, 3), bool)
        choice[4, 0] = True
        fail = np.array([[0.1, 0.6, 0.07], [0.2, 0.1, 0.03]])
        row = np.array([0.7, 0.3])
        r = v.risk.metrics(choice, fail, row)
        np.testing.assert_allclose(r[0, :, 0], 0.3)
        np.testing.assert_allclose(r[0, :, 4], 0.8)
        np.testing.assert_allclose(r[0, :, 10], 0.7)
        np.testing.assert_allclose(r[0, :, 11], 0.6)
        np.testing.assert_allclose(r[1, :, :9], 0.1)
        np.testing.assert_equal(r[1, :, 10:], 0)

    def test_timing(self):
        world = np.zeros((2, 1, 4), np.int8)
        masks = np.eye(4, dtype=bool)
        k = np.broadcast_to(np.eye(3), (2, 2, 3, 3)).copy()
        k[:, 1] = np.array([1, 0, 0])
        r = np.zeros((2, 2, 1, 1, 3, 1))
        r[..., 0, 0] = 1
        states, y, _ = v.path.propagate(world, masks, k, r)
        np.testing.assert_array_equal(
            y[0, 0, :, :, 0, 0, 0], np.triu(np.ones((4, 4)), k=1)
        )
        np.testing.assert_allclose(states.sum(-1), 1)

    def test_audit_axes(self):
        # Two purchase actions, nine readers and 129 distinct prior states.
        ans = np.zeros((9, 1, 129), dtype=bool)
        buy = np.broadcast_to(np.array([False, True])[:, None, None], (2, 1, 129))
        got = v.law.check(buy, ans, np.array([[[0.72, 0.08], [0.18, 0.02]]]))
        risk = v.risk.metrics(ans, np.array([[0.2, 0.8, 0.1]]), np.ones(1))
        v.compare_risk(got, risk)
