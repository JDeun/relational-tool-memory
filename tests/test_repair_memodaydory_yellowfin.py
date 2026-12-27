import unittest

import rtm_repair_memodaydory_yellowfin as y
import torch


class Correct(unittest.TestCase):
    def test_separation(self):
        with self.assertRaises(ValueError):
            y.audit([2308901, 2308901])
        env = y.audit([2308701])[0]["environments"]
        with self.assertRaises(ValueError):
            y.combine([env[-1]], 2)

    def test_transposition(self):
        raw = torch.ones(12, 3, 5, dtype=torch.int8)
        z = raw.clone()
        z[0, :, 0] = -1
        z[0, :, 4] = -1
        log = y.g.Ledger(raw, z)
        other = y.swapped(log)
        self.assertTrue(y.equal(y.total(log) + y.correction(log), y.total(other)))
        self.assertEqual(int(y.correction(log)[0, 0]), -4)
        self.assertTrue(y.equal(y.swapped(other).outcomes, z))

    def test_center(self):
        current = y.g.Ledger(torch.ones(1, 3, 5), torch.ones(1, 3, 5))
        mu, roles = y.infer(torch.zeros(3, 4), current)
        self.assertTrue(torch.allclose(mu, torch.full_like(mu, 0.25)))
        self.assertEqual(roles.tolist(), [0, 0, 0])

    def test_gate(self):
        y.o.t.setup()
        stack = y.o.t.make(4004011)
        v, diag = y.read_vector(stack)
        self.assertLess(diag["error"], 1e-9)
        q = torch.tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]], dtype=y.DT)
        mu = torch.tensor([[0.25, -0.5, 0.75]], dtype=y.DT)
        co = torch.ones(2, dtype=y.DT)
        x, s, _ = y.branch(stack, v, co, mu, q, "native")
        direct, _, _ = y.branch(stack, v, co, mu, q, "direct")
        self.assertTrue(torch.allclose(x, direct, atol=1e-8))
        self.assertTrue(torch.equal(torch.sign(s), torch.sign(x)))

    def test_restore(self):
        y.o.t.setup()
        stack = y.o.t.make(4004012)
        v, _ = y.read_vector(stack)
        row = {"wire": 4004013, "past": 4004014, "test": 4004015}
        d = y.rematch(stack, v, torch.ones(2, dtype=y.DT), row, 4)
        self.assertEqual((d["replayed_per_phase"], d["old_bytes"]), (4, 360))
