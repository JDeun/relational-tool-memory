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
