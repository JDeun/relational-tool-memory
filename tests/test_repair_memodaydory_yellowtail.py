import unittest

import rtm_repair_memodaydory_yellowtail as y
import torch

a = y.a


class ReadTest(unittest.TestCase):
    def test_decay(self):
        z = torch.arange(6, dtype=y.D).reshape(1, 2, 3, 1)
        p = torch.tensor([[0, 0.25, 0.5, 0.75, 1, 0.875]], dtype=y.D)
        actual = y.advance(z, p)
        self.assertTrue(torch.equal(actual.flatten(1), p * z.flatten(1)))

    def test_bad_multiplier(self):
        z = torch.ones(1, 2, 3, 1, dtype=y.D)
        with self.assertRaises(ValueError):
            y.advance(z, torch.full((1, 6), 1.0625, dtype=y.D))

    def test_full(self):
        seed = y.audit(4104001)[0]
        row = y.run(seed, a.SHIFT, 11)
        self.assertEqual(row["protected"], 11)
        self.assertEqual(row["ledger_bytes"], 30)
        self.assertEqual(row["state_bytes"], 48)
        self.assertEqual(row["arms"]["raw"]["different"], 0)

    def test_all_channels(self):
        seed = y.audit(4104011)[0]
        d = a.Device(a.BASIC, seed, 2)
        st = a.evidence(d.ledger, a.BASIC)
        direct = a.expand(st, a.BASIC)
        for i in range(8):
            for code in range(1 if i == 0 else 2 if i < 5 else 4):
                event = a.Reply(
                    torch.tensor([i, i]), a.SIGN, torch.tensor([code, code])
                )
                f = y.revised(d.ledger, st, a.BASIC, event)
                self.assertTrue(
                    torch.equal(
                        y.scan(f).flatten(1) * (y.U * y.ONE), a.after(direct, event)
                    )
                )

    def test_tie(self):
        self.assertEqual(
            y.label(torch.tensor([0.0, -1e-12, -1e-10])).tolist(), [1, 1, -1]
        )
        with self.assertRaises(ValueError):
            y.label(torch.tensor([float("inf")]))
