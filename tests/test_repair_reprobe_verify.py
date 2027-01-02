import unittest

import numpy as np
from rtm_repair_reprobe_check import _replay
from rtm_repair_reprobe_policy import histories
from rtm_repair_reprobe_verify import validate


class Counterfactuals(unittest.TestCase):
    def test_boundary_routing(self):
        rng = np.random.default_rng(7152)
        q = rng.random((4, 16))
        q[:, :4] = [0.0, 0.5, 1.0, 0.1]
        second, state = _replay(q)
        history = np.array([[str(i), f"r{i}"] for i in range(64)])
        prior = np.zeros((4, 2, 2, 11, 16), np.int8)
        prior[:, :, :, 8] = state[:, :, :, 0, 1]
        past = {
            "q": q,
            "historyReply": history[:, 1].reshape(16, 2, 2).transpose(0, 2, 1),
            "state": prior,
        }
        got = histories({"historyExample": history}, past)
        np.testing.assert_array_equal(got[0], second)
        np.testing.assert_array_equal(got[1], state)

    def test_detect_changed_baseline(self):
        second = np.zeros((4, 2, 2, 9, 16), np.int8)
        second[:, :, :, :2] = -1
        state = np.zeros((4, 2, 2, 2, 9, 16), np.int8)
        d = np.zeros((2, 4, 2, 2, 2, 9, 25, 2), np.int8)
        prior = {
            "state": np.zeros((4, 2, 2, 11, 16), np.int8),
            "decision": np.zeros((2, 4, 2, 2, 11, 25, 2), np.int8),
        }
        fixed = {"second": second, "state": state, "decision": d}
        validate(fixed, (second, state, d), prior)
        prior["state"][0, 0, 0, 8, 5] = 1
        with self.assertRaisesRegex(ValueError, "controls"):
            validate(fixed, (second, state, d), prior)
