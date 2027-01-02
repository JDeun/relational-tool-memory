import unittest
from fractions import Fraction as Q
from unittest.mock import Mock

import rtm_repair_memodaydory_amethyst as a
import torch


class Amethyst(unittest.TestCase):
    def test_tape(self):
        tree = ("R", 0, ("F", ("R", 1, 0), 0))
        self.assertEqual(a.follow(tree, a.TAPES[1]), (1, "RFR"))

    def test_stop(self):
        self.assertEqual(a.follow(0, a.TAPES[0]), (0, ""))

    def test_reverse(self):
        rows = torch.tensor([[0, -1, 1, 1, -1, 1, 1.5], [0, 1, -1, -1, 1, 1, 1.5]])
        self.assertEqual(a.reverse(rows).tolist(), [1, 0])

    def test_pairs(self):
        stats = a.paired(
            torch.tensor([True, True, True, False]),
            torch.tensor([False, True, True, True]),
            torch.tensor([1, 0, 3, 2]),
        )
        self.assertEqual(
            stats, {"selected_pairs": 1, "same_sign": 0, "opposite_sign": 1}
        )

    def test_round(self):
        law = Mock()
        law.plan.return_value = (0, (1, 0))
        mask, calls = a.routes(torch.tensor([0.5, 0.5 / 64]), law, a.TAPES[0])
        self.assertEqual(calls, ["", ""])
        self.assertEqual(mask.tolist(), [True, False])
        self.assertEqual(
            law.plan.call_args_list[0].args, (Q(1, 4), Q(1, 16), Q(1, 1024))
        )
        self.assertEqual(law.plan.call_args_list[1].args[0], 0)
