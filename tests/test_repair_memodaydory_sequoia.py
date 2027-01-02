import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_sequoia as s
import torch


class Sequoia(unittest.TestCase):
    def make(self, seed):
        controls, raw = s.sample({"seed": seed, "port": 1}, seed + 15, 4)
        return s.Bank(
            s.ash.t.make(seed),
            s.elm.parameters(seed),
            controls,
            raw,
            (F(1, 8), F(7, 8)),
        )

    def test_repair(self):
        a, b = self.make(1745591), self.make(1745592)
        rows = s.check(a, b)
        self.assertEqual([r["stage"] for r in rows], ["correct", "undo", "redo"])
        self.assertTrue(torch.equal(a.current[:, 0], -a.original[:, 0]))

    def test_prior(self):
        x = torch.ones((2, 15), dtype=s.DT)
        x[0].neg_()
        self.assertEqual(s.estimate(x, (F(1), F(0))).tolist(), [1, 0])

    def test_alias(self):
        a = self.make(1745593)
        with self.assertRaises(KeyError):
            a.change(99)
        self.assertTrue(torch.equal(a.current, a.original))

    def test_answer_ignores_depth(self):
        a = torch.zeros(1, 3, 3, dtype=torch.long)
        b = a.clone()
        a[0, 0, 1] = 2
        b[0, 0, 0] = 3
        b[0, 1, 1] = 2
        self.assertEqual(s.changes((a,), (b,)), {"first": 1, "actions": 1, "answer": 0})
