import unittest

import rtm_repair_memodaydory_oyster as y
import torch


class PaidChoices(unittest.TestCase):
    def test_splits(self):
        d = y.families()
        self.assertEqual(len(d["test"]), 8)
        self.assertEqual(len(set(d["dev"] + d["test"])), 16)
        with self.assertRaises(ValueError):
            y.seeds([2101001, 2101003])

    def test_basis(self):
        self.assertTrue(
            torch.equal(y.BASIS.T @ y.BASIS, torch.eye(64, dtype=torch.long) * 64)
        )
        self.assertTrue(torch.equal(y.n.address(*y.VALUES.T), torch.arange(64)))

    def test_fit(self):
        a = y.VALUES
        log = y.Log(a[:, :3], *a[:, 3:].T, y.BASIS[:, 47])
        q, _, cell, info = y.fit(log, log)
        self.assertEqual(info["k"], 1)
        self.assertEqual(info["masks"], [47])
        self.assertTrue(torch.equal(q, cell))

    def test_blind(self):
        r, env = y.draw(3800001, 8, (1, 1, -1, 1))
        a = r[:, 0]
        self.assertTrue(torch.equal(env.ask(a), env.ask(-a)))
        self.assertEqual(tuple(env.finish(a, -a).shape), (8,))
        with self.assertRaises(ValueError):
            env.ask(a * 0)
        self.assertEqual(y.Log._fields, ("r", "a", "z", "b", "reward"))

    def test_ceiling(self):
        q = y.true_score((1, 1, 1, 0))
        lo = y.optimize(q, 2, 2)
        hi = y.optimize(q, 10, 2)
        self.assertEqual(lo.bits, 2)
        self.assertTrue(torch.equal(lo.a, y.VALUES[:8, 2]))
        self.assertTrue((hi.a == -1).all())
        self.assertTrue(
            torch.equal(y.reply(lo, lo.a, lo.ids, lo.a * 0 - 1), y.VALUES[:8, 0])
        )
        self.assertTrue(
            torch.equal(y.reply(lo, lo.a, lo.ids, lo.a * 0 + 1), y.VALUES[:8, 1])
        )

    def test_width(self):
        q = torch.randn(64, dtype=y.DT, generator=y.n.rng(3800002))
        r = y.VALUES[:8, :3]
        for bits in (0, 1, 2):
            policy = y.optimize(q, 2, bits)
            self.assertLessEqual(policy.bits, bits)
            if bits == 2:
                a = policy.a
                self.assertTrue(torch.equal(a, y.first(q, r, 2)))
                for z in (a, -a):
                    self.assertTrue(
                        torch.equal(
                            y.reply(policy, a, policy.ids, z), y.second(q, r, a, z)
                        )
                    )
        with self.assertRaises(ValueError):
            y.optimize(q, 2, 3)

    def test_signed_fee(self):
        q = torch.zeros(64, dtype=y.DT)
        self.assertTrue((y.first(q, y.VALUES[:8, :3], 0) == -1).all())
        q[y.VALUES[:, 3] == 1] = 2 / 16
        self.assertTrue((y.first(q, y.VALUES[:8, :3], 2) == 1).all())


if __name__ == "__main__":
    unittest.main()
