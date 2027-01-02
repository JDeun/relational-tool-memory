"""Hand cases for JAY repair and routing."""

import unittest

import rtm_repair_memodaydory_jay as jay
import torch


class JayTests(unittest.TestCase):
    def test_only_requested_port(self):
        rows = torch.tensor([[1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0]] * 4)
        action = torch.arange(4)
        idx, a = jay.observe(rows, torch.full((4,), 4), action)
        _, b = jay.observe(rows, torch.full((4,), 5), action)
        self.assertEqual(idx.tolist(), [1, 2, 3])
        self.assertEqual(a.tolist(), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        self.assertEqual(b.tolist(), [[1, 0, 0], [0, 1, 0], [0, 0, -1]])

    def test_discrete_and_real_checks(self):
        zero = torch.zeros((2, 1))
        a = jay.Trace(zero.long(), zero, zero, zero)
        with self.assertRaises(ArithmeticError):
            jay.compare(a, a._replace(discrete=a.discrete + 1))
        with self.assertRaises(ArithmeticError):
            jay.compare(a, a._replace(caches=zero + 1e-7))

    def test_replay_one_stop_and_one_check(self):
        jay.robin.a.t.setup()
        stack = jay.robin.a.t.make(7103)
        params = jay.robin.parameters(270)
        for p in params:
            p.zero_()
        params[7][0] = 20  # D strongly preferred unless it is a copy.
        rows = torch.ones(2, 8, dtype=jay.robin.DT)
        rows[:, 5] = -1
        q = torch.tensor([0.25, 0.75], dtype=jay.robin.DT)
        state = jay.prefix(stack, params, rows, q)
        result = jay.replay(stack, params, state, rows, q, torch.tensor([4, 5]))
        self.assertEqual(result.discrete.tolist(), [[0, 0, 0, 0], [1, 0, -1, 0]])
