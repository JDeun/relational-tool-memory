import unittest
from fractions import Fraction as Q
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_flicker as f
import torch


class ThreeWayInteraction(unittest.TestCase):
    def test_positive_and_negative_relation_change_only_weak_channel(self):
        row = (3, 3, -1)
        self.assertEqual(
            f.posterior(row, f.RATES, Q(0)), (Q(13, 14), Q(13, 14), Q(-1, 4))
        )
        self.assertGreater(f.posterior(row, f.RATES, Q(3, 4))[2], 0)
        self.assertLess(f.posterior(row, f.RATES, Q(-3, 4))[2], 0)

    def test_table_order_and_removed_memory(self):
        x = torch.tensor([[1, -1, 1], [3, 3, -1], [-3, -3, -1]])
        p = f.read(x, f.RATES, Q(3, 4))
        for row, v in zip(x.tolist(), p, strict=True):
            self.assertEqual(
                v.tolist(), list(map(float, f.posterior(row, f.RATES, Q(3, 4))))
            )
        self.assertEqual(
            int(f.read(torch.zeros_like(x), f.RATES, Q(3, 4)).count_nonzero()), 0
        )
        with self.assertRaises(ValueError):
            f.read(torch.tensor([[2, -1, 1]]), f.RATES, Q(0))

    def test_labels_only_for_training(self):
        x = torch.tensor([[16, 1, 1, 0, 2, 2, 2, 5, 0, 0]])
        trial = f.m.Trial(x, torch.tensor([[1, -1, 1]]))
        model = f.fit(trial)
        self.assertEqual(model.rates, (Q(3, 5), Q(4, 5), Q(2, 3)))
        self.assertEqual(model.rho, -1)
        self.assertEqual(f.support(x).tolist(), [[1, -3, 1]])

    def test_protected_writes_ignore_distractors(self):
        x = torch.tensor([[23, 0, 0, 0, 2, 2, 3, 5] + [3] * 12])
        idx = torch.tensor([0, 4, 9])
        stack = SimpleNamespace(prev=[None])
        cache = f.m.k.g.cache.Cache(
            torch.zeros(1), torch.ones((1, 4, 3, 2), dtype=f.DT)
        )

        def shift(stack, prev, token):
            return prev._replace(state=prev.state + 2)

        with (
            patch.object(f.m.k.t, "expand", return_value=cache),
            patch.object(f.m, "advance", side_effect=shift),
        ):
            edited = f.protect(stack, x, idx)
        self.assertEqual((f.m.slots(edited, idx) / f.m.STEP).tolist(), [[-3, -1, 1]])

    def test_c_fixes_and_joint_losses(self):
        truth = torch.tensor([[1, 1, 1], [1, 1, 1]])
        current = torch.tensor([[-1, 1, 1], [1, 1, -1]])
        old = torch.tensor([[-1, 1, -1], [1, 1, 1]])
        r = f.compare(current, old, truth)
        self.assertEqual((r["c_fix"], r["c_loss"], r["different"]), (1, 1, 2))
        self.assertEqual((r["joint_fix"], r["joint_loss"]), (0, 1))

    def test_probe_law_at_thresholds(self):
        # A and B both positive. Product matches on draw 6 but not 7.
        draws = [
            torch.ones((2, 2), dtype=torch.long),
            torch.tensor([6, 7]),
            torch.tensor([[5, 5, 6, 6, 6, 5, 4], [0, 0, 0, 1, 1, 1, 5]]),
            torch.full((2, 1), 19),
            torch.zeros((2, 12), dtype=torch.long),
        ]
        with patch.object(torch, "randint", side_effect=draws):
            sample = f.generate(50, 2, 16, Q(3, 4))
        self.assertEqual(sample.hidden.tolist(), [[1, 1, 1], [1, 1, -1]])
        self.assertEqual(f.support(sample.tokens).tolist(), [[1, -1, 1], [3, 3, 1]])
