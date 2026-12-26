import unittest

import numpy as np
from rtm_repair_memodayalignment_policy import check, combine


class AlignmentPolicyTest(unittest.TestCase):
    def test_boundaries(self):
        prob = np.full(64, 0.5)
        prob[:4] = [0.5 + 5e-13, 0.7, 0.3, 0.6999]
        pair = np.zeros((64, 4, 2, 2))
        pair[:, :, 0, :] = [-0.75, 1]
        pair[:, :, 1, :] = [0.75, -1]
        choice, early, _, score = combine(prob, pair)
        np.testing.assert_array_equal(choice[:4], [0, 1, 0, 1])
        np.testing.assert_array_equal(early[:4, 1], [0, 1, 1, 0])
        np.testing.assert_array_equal(score[:4, 1], [1, 0.75, -0.75, -1])
        prob[1] = np.nan
        with self.assertRaises(ValueError):
            combine(prob, pair)

    def test_timed_mismatch(self):
        z = np.zeros((4, 3, 128, 8, 8))
        obs = {
            "logits": z,
            "progress": z,
            "counter": z[0],
            "pair": np.zeros((64, 4, 2, 2)),
            "lengths": np.ones((64, 4, 2)),
            "order": np.arange(6),
            "tokens": np.ones((6, 64, 4)),
        }
        obs.update({k: np.zeros((6, 64, 4)) for k in ("mid", "score", "pred", "early")})
        ep = {"cpuLogits": z[:3], "analytical": z[:2], "order": obs["order"]}
        out = check(obs, ep)
        self.assertFalse(out["pred"].any())
        obs["early"][2, 1, 0] = 1
        with self.assertRaises(AssertionError):
            check(obs, ep)
