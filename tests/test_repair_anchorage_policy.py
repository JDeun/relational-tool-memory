import unittest

import numpy as np
import rtm_repair_anchorage_policy as policy


class ValueOfEvidence(unittest.TestCase):
    def setUp(self):
        self.obs = policy.NODES[(policy.NODES != 2).all(1)]

    def test_refuse_expensive(self):
        risk, action, h = policy.solve(self.obs, 0.5)
        np.testing.assert_array_equal(action, -1)
        np.testing.assert_allclose(risk[:, -1], 0.25)
        self.assertAlmostEqual(h[-1], 0)
        with self.assertRaises(ValueError):
            policy.solve(self.obs[:-1])
        with self.assertRaises(ValueError):
            policy.solve(self.obs, -1)

    def test_optional_order(self):
        risk, action, h = policy.solve(self.obs)
        self.assertTrue((risk[0] <= risk[1:] + 1e-12).all())
        np.testing.assert_allclose(policy.prior(self.obs).sum(1), 0.5)
        for i, row in enumerate(policy.NODES):
            left = np.flatnonzero(row == 2)
            self.assertTrue(all(k == -1 or k in left for k in action[:, i]))
            if not len(left):
                np.testing.assert_allclose(risk[:, i], (1 - h[i] ** 2) / 4)
            else:
                self.assertIn(action[1, i], (-1, left[0]))
                self.assertIn(action[2, i], (-1, left[-1]))

    def test_no_future_info(self):
        h, stop = policy.trust.freeze(self.obs)
        out = policy.trace(self.obs, {"h": h, "stop": stop})
        for (r, i), mean in np.ndenumerate(out["h"]):
            seen = []
            for step, j in enumerate(out["sequence"][r, i]):
                match = (self.obs[:, seen] == self.obs[i, seen]).all(1)
                np.testing.assert_array_equal(out["sequence"][r, match, step], j)
                if j < 0:
                    break
                self.assertNotIn(j, seen)
                seen.append(j)
            match = (self.obs[:, seen] == self.obs[i, seen]).all(1)
            np.testing.assert_array_equal(out["h"][r, match], mean)

    def test_compact_rule_for_this_prior_and_cost(self):
        # A post-hoc description of the solved policy, not a scoring shortcut.
        x = self.obs
        h, stop = policy.trust.freeze(x)
        out = policy.trace(x, {"h": h, "stop": stop})
        order = out["sequence"][0]
        recent = x[:, 2:].sum(1)
        fallback = np.where(x[:, 1] != 0, x[:, 1], x[:, 0])
        np.testing.assert_array_equal(order[:, 0], 3)
        np.testing.assert_array_equal(order[:, 1], 2)
        np.testing.assert_array_equal(order[:, 2], np.where(recent == 0, 1, -1))
        last = (recent == 0) & (x[:, 1] == 0)
        np.testing.assert_array_equal(order[:, 3], np.where(last, 0, -1))
        old = fallback * np.where(x[:, 2] == 0, 2 / 5, 4 / 13)
        current = np.sign(recent) * np.where(abs(recent) == 1, 4 / 5, 640 / 683)
        np.testing.assert_allclose(
            out["h"][0], np.where(recent != 0, current, old), atol=1e-12, rtol=0
        )
