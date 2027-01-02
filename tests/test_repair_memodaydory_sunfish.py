import unittest

import rtm_repair_memodaydory_sunfish as u
import torch


class Rechecking(unittest.TestCase):
    def setUp(self):
        self.plan = dict(zip(u.ROLES, range(3820010, 3820015), strict=True))
        self.wire = (1, -1, 1, 1)
        self.rule = u.s.Rule(
            1, torch.tensor([0, 1, 0, 1]), torch.tensor([1, -1, -1, 1])
        )
        self.stream = u.events(self.plan, self.wire, 5, 5)

    def test_seeds(self):
        self.assertEqual(len(u.audit([2106001])[0]), 5)
        with self.assertRaises(ValueError):
            u.audit([2106001, 2106004])

    def test_diagnostic(self):
        p = torch.tensor([0.5, 0.875, 0.125], dtype=u.DT)
        self.assertEqual(u.wants(p, "memory").tolist(), [True, False, False])
        torch.testing.assert_close(
            u.diagnostic(p, torch.tensor([-1, 0, 0])),
            torch.tensor([1 / 16, 0.875, 0.125], dtype=u.DT),
        )

    def test_receipts(self):
        e = self.stream[0]
        a = torch.ones_like(e.hidden)
        self.assertTrue(torch.equal(e.ask(-a), e.replies[:, 0]))
        self.assertTrue(torch.equal(e.ask(a), e.replies[:, 1]))
        self.assertEqual(int(e.diagnose(a < 0).count_nonzero()), 0)
        with self.assertRaises(ValueError):
            e.ask(a * 0)

    def test_condition(self):
        e = self.stream[0]
        r = e.r
        a = r[:, 2]
        z = e.ask(a)
        b = a * torch.where(z < 0, -r[:, 0], r[:, 1])
        paid = u.Receipt(r, a * 0, u.o.Observation(a, z, b, torch.ones_like(a)))
        pos, neg = u.likelihood(self.rule, paid)
        self.assertEqual(pos.tolist(), [30] * 5)
        self.assertEqual(neg.tolist(), [8] * 5)
        fail = u.likelihood(self.rule, u.edit(paid))
        self.assertTrue(torch.equal(pos + fail[0], 32 * a.abs()))

    def test_suffix(self):
        p = u.initial(5)
        ledger = []
        for e in self.stream:
            row, p, *_ = u.live(None, self.rule, e, None, p, "adaptive")
            ledger.append(row)
        first, *tail = ledger
        suffix = torch.eye(2, dtype=u.DT).expand(5, 2, 2)
        for row in tail:
            suffix = suffix @ u.matrix(self.rule, row)
        for old in (first, u.edit(first)):
            torch.testing.assert_close(
                u.revised(self.rule, old, suffix), u.replay(self.rule, [old, *tail])
            )

    def test_no_unpaid(self):
        e = self.stream[0]
        row, *_ = u.live(None, self.rule, e, None, u.initial(5), "filter")
        snapshot = u.held(None, self.rule, row, None, u.initial(5) * 0 + 0.5)
        self.assertFalse(snapshot.states)
        self.assertEqual(int(snapshot.actions[:, 1:].count_nonzero()), 0)

    def test_reapply(self):
        p = u.initial(5)
        ledger = []
        stack = u.o.t.make(3820021)
        prefix = torch.tensor([24, 25, 26, 27, 24])
        for e in self.stream:
            row, p, *_ = u.live(stack, self.rule, e, prefix, p, "memory")
            ledger.append(row)
        audit = u.restoration(stack, self.rule, ledger, prefix)
        self.assertEqual(audit["corrected_answered"], 5)
        self.assertLess(audit["maximum"], 1e-8)


if __name__ == "__main__":
    unittest.main()
