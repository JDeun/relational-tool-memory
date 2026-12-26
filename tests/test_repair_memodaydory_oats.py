import unittest
from collections import Counter
from unittest.mock import patch

import rtm_repair_memodaydory_oats as o
import torch


class OatsTest(unittest.TestCase):
    def test_signed_zero_and_fallback(self):
        tight = torch.tensor([-0.0, 1.0, -1.0, 1.003], dtype=o.a.DT).repeat(6)
        wide = torch.exp2(torch.arange(-116, 124, 10, dtype=o.a.DT))
        state = torch.stack([tight, wide]).reshape(2, 4, 3, 2)
        stats = Counter()
        recovered = o.recover(state, stats)
        reference = o.recover(state, None)
        self.assertTrue(torch.equal(recovered, reference))
        self.assertTrue(torch.signbit(recovered[0, 0, 0, 0]))
        self.assertEqual(float(recovered[0, 0, 1, 1]), 1)
        self.assertEqual(stats["compact"], 1)
        self.assertEqual(stats["frame_words"], 24 + 28)
        self.assertEqual(stats["direct_frame_words"], 52)
        self.assertEqual(stats["restored_state_words"], 48)
        self.assertEqual(stats["restored_relation_words"], 6)
        self.assertEqual(stats["tight_words"], stats["direct_tight_words"])

    def test_relation_mismatch_and_same_winner_logit_change(self):
        state = torch.zeros(1, 4, 3, 2)
        with (
            patch.object(o.rye, "unpack", return_value=((0,) * 24, (0,) * 3)),
            self.assertRaises(ArithmeticError),
        ):
            o.recover(state, Counter())
        with self.assertRaises(ArithmeticError):
            o.compare(torch.tensor([[2, 0]]), torch.tensor([[2, 1]]))

    def test_prefix_forks(self):
        o.a.t.setup()
        stack = o.a.t.make(178093)
        ids = torch.tensor([[0, 1], [5, 31]])
        with patch.object(o, "STEPS", 2):
            clean, _ = o.trace(stack, 2, ids, False)
            packed, costs = o.trace(stack, 2, ids, True)
        for label, count in (("prefix", 2), ("forced", 64), ("greedy", 4)):
            self.assertEqual(costs[label]["attempts"], count)
            self.assertEqual(o.compare(clean[label], packed[label])["decisions"], count)
        next_ids = clean["prefix"].argmax(-1)
        forced = clean["forced"].view(2, 32, 32)[torch.arange(2), next_ids]
        torch.testing.assert_close(clean["greedy"][:, 0], forced, rtol=0, atol=1e-10)
