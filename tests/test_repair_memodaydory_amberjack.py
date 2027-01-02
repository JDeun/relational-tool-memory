import itertools
import unittest

import rtm_repair_memodaydory_amberjack as a
import torch


class Check(unittest.TestCase):
    def test_discrete(self):
        z = torch.tensor(list(itertools.product(range(4), repeat=3)))
        for sign in a.CUBE:
            w = torch.cat([z * (sign == 1), z * (sign == -1)], 1)
            self.assertTrue(torch.equal(a.reduced(w), a.enumerated(w)))

    def test_probe(self):
        p = a.probe((16, 0, 16, 16))
        self.assertEqual(p[0, 0, 3, 0], 4096)
        self.assertEqual(p[0, 0, 2, 1], 4096)
        self.assertEqual(p[0, 1, 3, 3], 4096)
        self.assertTrue((p.sum(2) == 4096).all())

    def test_ties(self):
        act, first = a.best(torch.zeros((3, 8, 2), dtype=torch.long), "active")
        self.assertTrue((act == 0).all() and (first == 1).all())
        w = torch.ones(1, 6, dtype=torch.long)
        x = torch.ones(1, 3, dtype=torch.long)
        self.assertEqual(a.answer(w, x, torch.tensor([-1]), x).item(), -1)

    def test_no_wire_side_channel(self):
        seeds = a.wiring(4101001, 1)[0]
        dev = a.Device(a.BASIC, seeds, 4)
        with self.assertRaises(ValueError):
            dev.later()
        zero = torch.zeros(4, dtype=torch.long)
        reply = dev.respond(zero, zero + 1)
        self.assertTrue((reply.code == 0).all())
        with self.assertRaises(ValueError):
            dev.respond(zero, zero + 1)

    def test_update(self):
        seeds = a.wiring(4101011, 1)[0]
        d = a.Device(a.BASIC, seeds, 7)
        s = a.evidence(d.ledger, a.BASIC)
        factors = a.expand(s, a.BASIC)
        self.assertTrue((factors[:, 1:4, 0, 1] == s.link * 256).all())
        a.plan(factors, d.first, True)

    def test_uniform(self):
        x = torch.ones(2, 3, 2, 3, dtype=torch.int8)
        b = x[..., 0]
        stats = a.evidence(a.Ledger(x, b, b), (8, 5, 8, 8))
        self.assertTrue((stats.base == (16 * 8 * 8) ** 3).all())
        self.assertTrue((stats.terms == stats.base[:, None] * 8).all())

    def test_every_policy(self):
        row = a.environment(a.wiring(4101021, 1)[0], a.SHIFT, 13)
        summary = a.summarize([row])
        for data in summary.values():
            self.assertEqual(data["pair_fixed"] - data["pair_lost"], data["pair_gap"])
            self.assertEqual(sum(data[k] for k in a.ACTIONS), 13)
            self.assertEqual(data["net256_loo"], 0)
