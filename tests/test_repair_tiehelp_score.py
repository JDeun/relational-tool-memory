import unittest

import numpy as np
import rtm_repair_tiehelp_score as s


class Credit(unittest.TestCase):
    def setUp(self):
        self.idx = np.array(list(np.ndindex(8, 2, 2, 4)))[:, :3]
        self.choice = np.zeros((2, 2, 13, 128))
        self.policy = {
            "newChoice": self.choice,
            "newGate": np.ones((2, 128), bool),
            "newPassed": np.ones(2, bool),
        }

    def test_perfect(self):
        self.choice[:, :, 1] = 1 - 2 * self.idx[:, 2]
        out = s.evaluate("new", self.policy, self.idx)
        self.assertTrue(out["newAccepted"].all())
        np.testing.assert_allclose(out["newCeiling"], 0.5)
        np.testing.assert_allclose(out["newDelta"], 0.5)
        np.testing.assert_allclose(out["newTransitions"][0, 0], [128, 0, 64, 0])

    def test_guard(self):
        self.choice[:, :, 1, :16] = 1 - 2 * self.idx[:16, 2]
        out = s.evaluate("new", self.policy, self.idx)
        self.assertFalse(out["newAccepted"].any())
        self.choice[:, :, 1] = 1 - 2 * self.idx[:, 2]
        self.choice[:, :, 9] = self.choice[:, :, 1]
        out = s.evaluate("new", self.policy, self.idx)
        np.testing.assert_array_equal(out["newAccepted"][0, 1], [True, True, False])

    def test_empty(self):
        self.policy["newGate"][:] = False
        out = s.evaluate("new", self.policy, self.idx)
        self.assertFalse(out["newAccepted"].any())
        np.testing.assert_array_equal(out["newConditional"], 0)
        self.choice[0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            s.evaluate("new", self.policy, self.idx)
