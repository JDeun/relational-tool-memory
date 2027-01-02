import unittest

import rtm_repair_memodaydory_opah as o
import torch

a = o.a


class TestTransfer(unittest.TestCase):
    def test_bayes(self):
        z = torch.tensor([1.0, 3.0], dtype=o.D).log().expand(o.N, -1)
        q, err, clips = o.conditioned(o.uniform(), z)
        self.assertLess(err, 1e-15)
        self.assertEqual(clips, 0)
        self.assertAlmostEqual(float(q[0, 1]), 0.75)

    def test_clip(self):
        log = torch.tensor([-40, 0], dtype=o.D).expand(o.N, -1)
        post, _, clips = o.conditioned(o.uniform(), log)
        self.assertEqual(clips, 1)
        self.assertGreater(float(post[0, 0]), 0)
        self.assertLess(float(post[0, 0]), 1e-12)

    def test_no_feedback_leakage(self):
        x = o.uniform()
        y = x.roll(1, 1)
        y[:, 0] = 1
        y[:, 1] = 0
        next_prior = o.next_prior(x, y)
        self.assertEqual(next_prior[:, 1].tolist(), [1 / 16, 1 / 16, 0, 0.5, 0.5, 0])

    def test_short(self):
        row = o.stream(o.seeds(4105001, 1)[0], a.SHIFT, (1, 2, 1), 4)
        result = o.pool([row, row])
        self.assertEqual(result["summary"]["direct"]["different_answers"], 0)
        self.assertEqual(result["summary"]["direct"]["different_action"], 0)
        self.assertLess(result["max_direct_gap"], 1e-10)
        self.assertEqual(len(row["trace"]), 4)
        self.assertEqual(row["trace"][0]["future"], row["trace"][1]["before"])

    def test_disjoint(self):
        with self.assertRaises(ValueError):
            o.seeds(4105001, 41)
