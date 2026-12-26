import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion_score as score


class TestFusionScore(unittest.TestCase):
    def test_counterfactual(self):
        clean = np.arange(32) // 2 % 2
        direct = np.column_stack((clean, 1 - clean))
        p = np.broadcast_to(clean, (3, 5, 9, 32)).astype(float)
        p[:, :, 7] = 1 - clean
        u = score.paired(p, p[:, :, 0], direct)
        np.testing.assert_array_equal(u[1, 1, 7], direct[:, ::-1])
        np.testing.assert_array_equal(u[0, 0, 10], direct)
        with self.assertRaises(AssertionError):
            score.paired(p, p[:, :, 0], direct[:, [0, 0]])
        p[0, 2, 7] = clean
        with self.assertRaises(AssertionError):
            score.paired(p, p[:, :, 0], direct)

    def test_roundtrip(self):
        q = np.random.default_rng(0).integers(0, 3, (93, 32), dtype=np.int8)
        v = score.pack(q)
        np.testing.assert_array_equal(
            ((v[..., None] >> (2 * np.arange(4))) & 3).reshape(q.shape), q
        )
        q[0, 7] = 3
        with self.assertRaises(ValueError):
            score.pack(q)

    def test_costs(self):
        scores = np.zeros((3, 2, 11, 2, 6, 20, 11))
        scores[..., 2] = 1
        scores[:, :, 4, ..., 1] = scores[:, :, 4, ..., 10] = 0.03
        s = score.summarize(scores)
        self.assertTrue(s["usesRelation"] and s["close"] and not s["unique"])
        scores[1, 1, -1, 0, 0, 0, 7] = 2
        with self.assertRaises(AssertionError):
            score.summarize(scores)
