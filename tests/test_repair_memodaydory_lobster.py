import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_lobster as l
import torch

o = l.o


class Receipts(unittest.TestCase):
    def setUp(self):
        u = torch.ones(3, dtype=torch.long)
        self.old = o.Observation(u, -u, u, -u)

    def test_audit(self):
        plan = l.audit_seeds(l.MASTERS)
        self.assertEqual(len({s for row in plan for s in row.values()}), 24)
        with self.assertRaises(ValueError):
            l.audit_seeds((2002101, 2002106))
        with self.assertRaises(ValueError):
            l.audit_seeds((2002995,))

    def test_no_imagined_receipts(self):
        ledger = l.Ledger(self.old)
        for stage in (0, 1):
            query = torch.tensor([1, 0, -1])
            self.assertEqual(ledger.resolve(stage, query).tolist(), [-1, 0, 0])
        self.assertEqual(ledger.bill(), [0, 0])

    def test_paid_revision_no_repurchase(self):
        ledger = l.Ledger(self.old)
        calls = []

        def ask(stage, idx, action):
            calls.append((stage, idx.tolist(), action.tolist()))
            return -action

        for stage in (0, 1):
            q = torch.tensor([-1, 1, -1])
            for _ in range(2):
                self.assertEqual(ledger.resolve(stage, q, ask).tolist(), [1, -1, 1])
                self.assertEqual(ledger.resolve(stage, -q * q).shape, q.shape)
                self.assertTrue(
                    torch.equal(ledger.resolve(stage, self.old.a), self.old.z)
                )
        self.assertEqual(calls, [(0, [0, 2], [-1, -1]), (1, [0, 2], [-1, -1])])

    def test_oracle_rejects_repeat(self):
        case = l.draw(373101, 3, 24, (-1, 1))
        ask = l.fresh_oracle(case.device, 373102)
        ask(1, torch.tensor([1, 2]), torch.tensor([1, -1]))
        with self.assertRaises(ValueError):
            ask(1, torch.tensor([2]), torch.tensor([1]))

    def test_stops_at_first_or_second(self):
        stack = o.t.make(373103)
        case = l.draw(373104, 3, 24, (1, -1))
        fit = o.initialize(373105)
        start = o.begin(o.setup(stack, case.x), fit, case.x.reports, "literal")
        with patch.object(o.b, "classify", return_value=-self.old.a):
            path = l.follow(stack, fit, start, l.Ledger(self.old), "defer")
            self.assertIsNone(path.second)
            self.assertEqual(path.obs.y.count_nonzero().item(), 0)
            path = l.follow(stack, fit, start, l.Ledger(self.old), "replay")
            self.assertTrue(torch.equal(path.obs.z, self.old.z))
            self.assertEqual(path.obs.y.count_nonzero().item(), 0)

    def test_mixed_defer(self):
        stack = o.t.make(373106)
        case = l.draw(373107, 3, 24, (1, -1))
        fit = o.initialize(373108)
        start = o.begin(o.setup(stack, case.x), fit, case.x.reports, "direct")
        with patch.object(
            o.b,
            "classify",
            side_effect=[torch.tensor([1, -1, 1]), torch.tensor([1, -1])],
        ):
            path = l.follow(stack, fit, start, l.Ledger(self.old), "defer")
        self.assertEqual(len(path.second.logit), 2)
        self.assertEqual(path.obs.y.tolist(), [-1, 0, 0])

    def test_small_restoration(self):
        stack = o.t.make(373109)
        case = l.draw(373110, 5, 24, (-1, -1))
        result = l.evaluate(stack, o.initialize(373111), case, 373112)
        summary = l.summarize([result])
        self.assertTrue(summary["restored"])
        self.assertTrue(summary["expanded_ok"])
        for carrier in ("literal", "direct"):
            paths = summary[carrier]
            fresh = paths["fresh"]
            self.assertEqual(fresh["answered"], 5)
            self.assertEqual(fresh["extra_first"], fresh["proposed_change"])
            self.assertEqual(fresh["extra_second"], fresh["second_change"])
            self.assertEqual(paths["defer"]["defer_first"], fresh["extra_first"])
            self.assertEqual(
                paths["replay"]["defer_second"], paths["replay"]["second_change"]
            )
            self.assertEqual(paths["replay"]["extra_first"], 0)
