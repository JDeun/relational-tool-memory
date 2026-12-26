import unittest

import rtm_repair_memodaydory_neon as n
import torch


class TestNeon(unittest.TestCase):
    def test_no_requests(self):
        self.assertEqual(n.follow(0, ((), ())), (0, 0, 0))
        self.assertEqual(n.follow(1, ((), ())), (1, 0, 0))

    def test_independent_tape_positions(self):
        tree = ("F", 0, ("R", ("F", 0, 1), 0))
        self.assertEqual(n.follow(tree, n.TAPES[0]), (1, 1, 2))
        self.assertEqual(n.follow(tree, n.TAPES[1]), (0, 0, 1))

    def test_regular_tape(self):
        tree = ("R", 1, ("R", ("R", 0, 1), 0))
        self.assertEqual(n.follow(tree, n.TAPES[1]), (1, 3, 0))

    def test_answer(self):
        result = n.decide(
            torch.tensor([1, 1, 0]),
            torch.tensor([1, 0, 0]),
            torch.tensor([True, False, True]),
            torch.tensor([[0.9, 0.3], [0.5, 0.4]]),
        )
        self.assertEqual(result.tolist(), [0, 1, 1])

    def test_read_indices(self):
        n.g.f.u.setup()
        a = n.g.prepare(52, 3)
        m = torch.tensor([False, True, False])
        x = n.g.f.j.features(torch.arange(3))
        y, k = n.selected_read(
            a, 4, m, x, torch.zeros(40, dtype=torch.float64), "matrix"
        )
        self.assertEqual(k, 0)
        self.assertEqual(y.counts["intervene"], 1)

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            n.follow(("X", 0, 1), n.TAPES[1])
