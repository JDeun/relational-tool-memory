import unittest

import rtm_repair_memodaydory_lapwing as w
import torch


class Ledger(unittest.TestCase):
    def test_early_and_late(self):
        first = torch.tensor([0, 1, 15, 16, 16, 16])
        b = torch.tensor([1, 4, 16, 0, 4, 16])
        new, old = w.counts(first, b)
        self.assertEqual(new.tolist(), [16, 16, 16, 0, 4, 16])
        self.assertEqual(old.tolist(), [1, 2, 16, 0, 4, 16])

    def test_deny_false_pass(self):
        with self.assertRaises(ArithmeticError):
            w.counts(torch.tensor([2]), torch.tensor([2]))

    def test_charge_old_prefill(self):
        b = torch.zeros(256, dtype=torch.long)
        b[:2] = 4
        first = torch.full_like(b, 16)
        first[1] = 1
        new, old = w.counts(first, b)
        a = w.account(first, b, new, old)
        self.assertEqual(a["target"]["all"], 4 * 224 + 8 + 20 + 6)
        self.assertEqual(a["unrelated"]["all"], 4 * 32)
        with self.assertRaises(ArithmeticError):
            w.account(first, b, new, old + 1)

    def test_inverse_only(self):
        b = torch.ones(256, dtype=torch.long)
        first = torch.full_like(b, 16)
        a = w.account(first, b, b, torch.zeros_like(b), True)
        self.assertEqual(a["target"]["all"], 5 * 224)
