import unittest

import rtm_repair_memodaydory_capella as c
import torch


class CapellaTest(unittest.TestCase):
    def test_base(self):
        x = c.y.moments(c.y.GRID[21:24])
        for kind in c.KINDS:
            answers, first = c.policy(x, kind)
            control = c.a.plan(c.y.k.GRID, kind, 1)
            self.assertTrue(answers.equal(control.answers[:, :5]))
            self.assertTrue(first.equal(control.actions[:, 0]))

    def test_symmetric(self):
        v = torch.zeros(1, 4, dtype=torch.double)
        for kind in c.KINDS:
            answer, first = c.policy(v, kind)
            self.assertEqual(first.tolist(), [0])
            self.assertEqual(int(answer.sum()), 0)
        self.assertEqual(
            c.expected(c.policy(v, "joint"), c.scores(v, "joint")).tolist(),
            [[0.5, 0.25, 0.0, 0.375]],
        )

    def test_certain(self):
        x = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        ev = c.expected(c.policy(x, "joint"), c.scores(x, "joint"))
        self.assertEqual(ev.tolist(), [[1.0, 1.0, 1.0, 127 / 128]])

    def test_probe(self):
        cases = c.Cases(
            torch.arange(3), None, torch.tensor([[9, 9], [0, 9], [9, 1]]), None
        )
        plan = torch.tensor([[0, 1, 2, 3, 4]] * 3), torch.arange(3)
        self.assertEqual(c.trace(plan, cases)[:, 0].tolist(), [0, 1, 4])
