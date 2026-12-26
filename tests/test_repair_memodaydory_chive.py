"""Small, synthetic checks only. No fitted models or training examples."""

import unittest

import rtm_repair_memodaydory_chive as chive
import torch


class ChiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chive.a.r.a.t.setup()

    def test_fixed_consistent_targets(self):
        batch = chive.mock_batch()
        for first, second in zip(batch, chive.mock_batch(), strict=True):
            self.assertTrue(torch.equal(first, second))
        z, q, actions, signs, now, links, later = batch
        self.assertEqual(len(z.unique(dim=0)), 32)
        self.assertEqual(set(q.tolist()), {1 / 8, 1 / 2, 7 / 8})
        self.assertEqual((2 * actions + signs).unique().numel(), 12)
        torch.testing.assert_close(now.sum(-1), torch.ones_like(q))
        torch.testing.assert_close(links.sum(2), now[:, None, :].expand(-1, 6, -1))
        selected = links[torch.arange(len(z)), actions, signs]
        torch.testing.assert_close(later, selected / selected.sum(-1, keepdim=True))

    def test_two_histories_for_each_mode(self):
        stack = chive.a.r.a.t.make(11)
        initial = chive.a.r.parameters(23)
        batch = tuple(t[:2] for t in chive.mock_batch())
        for mode in chive.a.MODES:
            with self.subTest(mode=mode):
                check = chive.compare(stack, initial, mode, batch)
                self.assertTrue(check["within_tolerance"], check)
                self.assertEqual(
                    check["gradient_elements"], sum(p.numel() for p in initial)
                )
                if mode != "split":
                    self.assertLessEqual(check["readout_offset_spread"], 1e-9)
                    self.assertEqual(check["decision_disagreements"], 0)

    def test_nonfinite_comparison_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            chive._max_abs(torch.tensor([float("nan")]))
