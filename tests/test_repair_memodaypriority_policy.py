import unittest

import numpy as np
from rtm_repair_memodaypriority_data import sample
from rtm_repair_memodaypriority_fit import features, fit, signals
from rtm_repair_memodaypriority_policy import decide


class PriorityPolicyTest(unittest.TestCase):
    def test_blind_direct(self):
        obs = sample(3, 441, 3)
        out = decide(obs, np.array([1.0, 0.25]))
        np.testing.assert_array_equal(out["progress"][0], 0.5)
        np.testing.assert_array_equal(out["prob"][0, :, 3], out["prob"][0, :, 4])
        h, v = signals(obs["history"], obs["actions"], obs["observed"])
        expected = 0.5 + 0.25 * v[2]
        np.testing.assert_allclose(
            out["prob"][2, :, 4], expected.reshape(3, 64), atol=1e-12
        )
        self.assertTrue(np.any(out["counter"] != out["progress"][-1]))
        np.testing.assert_array_equal(features(h, v), features(-h, v))

    def test_symmetric_loss_and_no_self_vote(self):
        h = np.ones((1, 8))
        v = np.eye(1, 8)
        x = features(h, v)
        np.testing.assert_array_equal(x[0, 0], [1, 0])
        np.testing.assert_array_equal(x[0, 1], [0, 1])
        np.testing.assert_array_equal(
            fit(np.concatenate([x, x]), np.repeat([0, 1], 8)), [0, 0]
        )
