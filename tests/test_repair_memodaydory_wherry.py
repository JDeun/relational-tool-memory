import unittest

import rtm_repair_memodaydory_wherry as w
import torch


class WherryTest(unittest.TestCase):
    def setUp(self):
        self.net = w.g.network(441)
        self.theta = torch.arange(w.s.PARAMETERS, dtype=w.g.DT).cos() * 0.1
        self.log = torch.zeros(6, 4, 2, 2, dtype=torch.long)
        self.bits = torch.zeros(6, 8, dtype=torch.long)

    def test_edits(self):
        for signal in (True, False):
            r = w.revision(self.net, self.log, self.bits, False, self.theta, signal, 2)
            self.assertEqual(r["state"], 2)
            self.assertEqual(r["query"], 2)
        self.assertEqual(self.log.sum() + self.bits.sum(), 0)

    def test_cost(self):
        truth = torch.eye(6, dtype=w.g.DT)
        h = truth.new_full((6,), 0.5)
        cases = w.c.draws(truth, 77)
        plan = w.p.policy(truth, h, "F")
        record = w.assessment(truth, h, "F", cases, {"matrix": plan})["matrix"]
        self.assertAlmostEqual(record["expected"][-1], 0.75 - 1 / 256)
        self.assertEqual([sum(a) for a in zip(*record["byCell"])], record["sample"])

    def test_physical(self):
        counts = w.g.history(self.log)
        mem = w.g.memory(self.net, w.g.statistics(counts))
        cal = w.l.features(self.bits, True)
        dist, plans, route, errors = w.estimate(
            self.net,
            mem,
            cal,
            {"matrix": self.theta},
            w.g.population(counts),
            self.bits,
            True,
        )
        self.assertLess(max(errors.values()), 1e-11)
        self.assertTrue(torch.equal(dist["directH"][1], dist["population"][1]))
        self.assertEqual(plans["F"]["static"].actions.shape, (6, 5))
        self.assertIn("left", route)

    def test_independent(self):
        x = w.l.features(self.bits, False)
        options = w.g.memory(self.net, w.g.statistics(w.g.history(self.log)))
        a = w.build(self.net, options, x, {"matrix": self.theta}, "remove")
        y = w.l.features(1 - self.bits, False)
        b = w.build(self.net, options, y, {"matrix": self.theta}, "remove")
        self.assertTrue(a.first.equal(b.first))
        self.assertFalse(a.route.equal(b.route))
