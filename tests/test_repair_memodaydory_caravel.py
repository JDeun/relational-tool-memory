import unittest

import rtm_repair_memodaydory_caravel as c
import torch


class CaravelTest(unittest.TestCase):
    def test_product(self):
        w = torch.tensor([[0.5, 0, 0, 0, 0, 0.5]])
        self.assertEqual(c.product(w).tolist(), [[0.25, 0.25, 0, 0, 0.25, 0.25]])

    def test_scoring(self):
        answers = torch.tensor([0, 1, 2, 3])
        targets = torch.tensor([0, 2, 3, 2])
        z = c.hits(answers, targets)
        self.assertEqual(z.sum(1).tolist(), [2, 0, 1, 1])
        trace = torch.tensor([[0, 1, 2], [1, 1, 0], [2, 0, 0], [3, 2, 1]])
        a = (trace, ~z, z)
        b = (trace * 0, z, ~z)
        totals = dict(zip(c.FIELDS, c.record(a, b).sum(0).tolist()))
        self.assertEqual(
            [totals[k] for k in ["H", "J", "checks", "diffFirst", "winH", "lossJ"]],
            [4, 1, 5, 3, 4, 1],
        )

    def test_shift(self):
        s = torch.tensor([1, 3, 0, 2])
        self.assertTrue(c.label(s, "F").equal(c.label(s ^ 1, "F")))
        self.assertTrue(c.label(s, "Z").equal(1 - c.label(s ^ 1, "Z")))

    def test_extremes(self):
        cases = c.draws(torch.eye(6, dtype=c.g.DT), 11, 2)
        self.assertEqual(cases.cell.tolist(), cases.index.tolist())
        self.assertEqual(cases.probes.shape, (12, 2, 2))

    def test_restore(self):
        theta = torch.arange(148, dtype=c.g.DT).cos()
        log = torch.zeros((4, 4, 2, 2), dtype=torch.long)
        r = c.restore(c.g.network(6), log, theta, 2)
        self.assertEqual((r["state"], r["posterior"]), (2, 2))
        self.assertTrue((log == 0).all())
