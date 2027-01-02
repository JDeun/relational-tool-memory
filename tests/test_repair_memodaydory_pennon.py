import unittest

import rtm_repair_memodaydory_pennon as n
import torch


class PennonTest(unittest.TestCase):
    def test_plan(self):
        y = torch.tensor(
            [[[0.5, 0.5], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]]],
            dtype=torch.double,
        )
        prob = torch.tensor([[1.0, 0.5, 0.5, 0.5, 0.5]], dtype=torch.double)
        a = n.plan(y, prob, "single")
        self.assertEqual(a.pick.item(), 1)
        self.assertEqual(n.select(a, torch.tensor([[0, 1]])).item(), 0)
        self.assertEqual(n.select(a, torch.tensor([[1, 0]])).item(), 1)
        self.assertEqual(
            n.select(a, torch.tensor([[1, 1]]), torch.tensor([0])).item(), 0
        )
        b = n.plan(y[:, :1].expand_as(y), prob, "single")
        self.assertEqual(b.pick.item(), 0)

    def test_outputs(self):
        q = torch.tensor([[0.3, 0.2, 0.4, 0.1]], dtype=torch.double)
        for modes in n.p.REQUESTS:
            k = 2 ** len(modes)
            pi = torch.arange(2 * k, dtype=q.dtype)[None]
            pi = pi / pi.sum()
            table = n.p.first(modes)
            torch.testing.assert_close(
                n.explicit(q, pi, table), n.p.collapse(q, pi, table)
            )

    def test_net(self):
        a = torch.tensor([2, 1])
        t = torch.tensor([3, 1])
        for obj, val in zip(n.m.CRITERIA, [47, 31, 39], strict=True):
            ok = n.correct(a, t, obj)
            self.assertEqual(n.score(ok, torch.tensor([0, 2]), obj)["net32"], val)

    def test_censor(self):
        log = n.p.Log(
            torch.zeros(2, 4, 1, dtype=torch.long),
            torch.zeros(2, 3, 1, dtype=torch.long),
            1,
        )
        self.assertTrue(torch.equal(log.s, n.amend(log, 0, (1,)).s))
        self.assertEqual(int(n.amend(log, 0, (0,)).s.sum()), 1)
        self.assertEqual(int(log.s.sum()), 0)

    def test_groups_and_tie(self):
        y = torch.full((4, 7, 4), 0.25, dtype=torch.double)
        prob = torch.full((4, 7), 0.5, dtype=torch.double)
        prob[:, 0] = 1
        a = n.plan(y, prob, "balanced")
        self.assertEqual(a.pick.sum().item(), 0)
        out = n.assess(
            {"internal": a, "direct": a},
            torch.ones(4, 3, dtype=torch.long),
            torch.tensor([0, 1, 2, 3]),
            torch.tensor([0, 0, 1, 1]),
            {"all": torch.ones(4, dtype=torch.bool)},
            "balanced",
        )
        self.assertEqual(out["internal"]["groups"]["all"], [4, 4, 1, 0, 0, 0, 0, 0])
        self.assertEqual(out["direct"]["hold"]["pending"], 0)
        self.assertFalse(n.aggregate([out])["direct"]["everyIndividual"])
