import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wahoo as w
import torch


class SmallChecks(unittest.TestCase):
    def test_restrictions_reoptimize(self):
        scores = torch.zeros((2, 8, 2), dtype=torch.long)
        scores[:, 2, :] = 9
        scores[:, 5, :] = 8
        action, first = w.restrict(scores, "no_link")
        self.assertEqual(action.tolist(), [5, 5])
        self.assertEqual(first.tolist(), [1, 1])
        self.assertEqual(w.restrict(scores, "active")[0].tolist(), [2, 2])

    def test_uninformative(self):
        seeds = w.a.wiring(4102001, 1)[0]
        rates = (8, 8, 8, 8)
        device = w.a.Device(rates, seeds, 2)
        log, x = device.ledger, device.first
        policies = w.candidates(log, x, rates)
        values = w.evaluate(policies, log, x, rates)
        self.assertFalse(device.used)
        self.assertEqual(values["active"], w.Value(Q(3, 8), Q(3, 8)))
        self.assertEqual(values["do0"].net, Q(3, 8) - Q(1, 32))

    def test_frozen_reply_map(self):
        device = w.a.Device(w.a.SHIFT, w.a.wiring(4102011, 1)[0], 3)
        x = device.first
        joint = w.a.expand(w.a.evidence(device.ledger, w.a.BASIC), w.a.BASIC)
        plan = w.freeze(joint, x, w.a.plan(joint, x)[0], "do2")
        for code in range(4):
            reply = w.a.Reply(plan.action, plan.first, torch.full((3,), code))
            row = w.a.after(joint, reply)
            for k, q in enumerate(w.a.CUBE):
                answer = w.a.answer(row, x, plan.first, q.expand(3, 3))
                self.assertTrue(torch.equal(answer, plan.second[:, code, k]))

    def test_exact_loo(self):
        data = w.difference([Q(1, 3), Q(-1, 6), Q(1, 6)])
        self.assertTrue(data["strict"])
        self.assertFalse(data["strict_loo"])
        self.assertEqual(data["loo_min"], 0)
        self.assertEqual(data["wins"], 2)

    def test_shifted_evaluation(self):
        seeds = w.a.wiring(4102021, 1)[0]
        _, values = w.environment(seeds, w.a.SHIFT, 4)
        self.assertEqual(set(values), set(w.ARMS))
        self.assertEqual(values["oracle"].net, max(v.net for v in values.values()))
        self.assertEqual(values["stop"].pair, values["stop"].net)
