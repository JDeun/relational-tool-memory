import unittest

import rtm_repair_memodaydory_dogfish as d
import torch


class Interaction(unittest.TestCase):
    def test_seed(self):
        with self.assertRaises(ValueError):
            d.audit([2207901, 2207903])
        self.assertEqual(len(d.audit([2207905])[0]), 5)

    def test_address(self):
        rows = d.address(d.K.long(), d.C, d.A, torch.zeros(24, dtype=torch.long))
        self.assertEqual(rows.tolist(), list(range(0, 96, 4)))

    def test_ledger(self):
        sample, log = d.generate(3901041, 39, False)
        self.assertEqual(int(d.counts(sample).sum()), 39)
        self.assertTrue(torch.equal(sample.row, d.retrieve(log)))
        with self.assertRaises(ValueError):
            d.counts(d.generate(3901042, 3, True)[0])
        with self.assertRaises(ValueError):
            d.direct(d.generate(3901043, 3, True)[0])

    def test_supervised(self):
        ans = (torch.where(d.K >= 3, d.A, -d.A)[:, None] * d.X).long()
        tr = d.b.Trials(torch.arange(96), ans.flatten(), None)
        ridge, cut, points = d.direct(tr)
        self.assertEqual(points, [3, 3])
        self.assertTrue(torch.equal(d.b.decision(ridge), ans))
        self.assertTrue(torch.equal(cut, ans))

    def test_head(self):
        theta = torch.linspace(-0.01, 0.04, 81, dtype=d.t.DT, requires_grad=True)
        o = d.logits(None, "paired", "output", theta, None)
        self.assertEqual(o.size(), (24, 4))
        log = d.b.Trials(torch.arange(96), torch.ones(96), None)
        f = d.counts(log)
        learn, stats = d.fit(
            theta.detach(),
            f,
            f,
            lambda z: d.logits(None, "plain", "output", z, None),
            (1, 2),
        )
        self.assertEqual(len(learn), stats["trainable"])

    def test_revise(self):
        d.t.setup()
        stack = d.t.make(3901044)
        data, log = d.generate(3901045, 19, False)
        theta = torch.linspace(-0.01, 0.04, 81, dtype=d.t.DT)
        answers = d.logits(stack, "paired", 0, theta, None).flatten()
        checks = d.revisions(log, stack, theta, "paired", 0, answers)
        self.assertTrue(torch.equal(d.retrieve(log), data.row))
        self.assertEqual(checks["undo"], {"changed_from_start": 0, "exact": 19})
        self.assertEqual(checks["redo"], checks["correct"])
