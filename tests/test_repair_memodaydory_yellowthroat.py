import unittest

import rtm_repair_memodaydory_yellowthroat as y
import torch


class Challenge(unittest.TestCase):
    def test_revision(self):
        v = torch.tensor([1.0, 0.0], dtype=y.g.D)
        obs = y.Record(
            torch.ones(1, dtype=torch.long),
            torch.tensor([[[2.0, 0.0], [2.0, 0.0]]], dtype=y.g.D),
        )
        torch.testing.assert_close(y.adapt(obs, v, 0), y.PRIOR)
        self.assertEqual(y.adapt(obs, v, 1).argmax(), 0)
        self.assertEqual(y.adapt(y.counter(obs), v, 1).argmax(), 1)
        self.assertTrue(y.c.w.b.restored(obs, y.counter(y.counter(obs))))

    def test_null(self):
        x = torch.zeros(2, 2, 8, dtype=y.g.D)
        v = torch.eye(8, dtype=y.g.D)[2]
        self.assertTrue(torch.equal(x, y.regime(x, v, torch.ones(2), 10102873, 2)))
        torch.testing.assert_close(
            y.likelihood(x, 0 * v, 1), torch.ones(2, 3, dtype=y.g.D)
        )

    def test_marginal(self):
        c = y.c
        v = torch.eye(8, dtype=y.g.D)[2]
        frame = c.t.Basis(torch.eye(8, dtype=y.g.D)[:2], v)
        data = c.w.a.Inputs(
            torch.arange(48, dtype=y.g.D).view(3, 2, 8) / 20,
            torch.ones(3, 5, dtype=torch.long),
        )
        table = (None, torch.full((32, 4, 3), 0.5, dtype=y.g.D))
        receipt = torch.arange(3)
        test = c.read(y.joint(data, frame, table, c.PRIOR, v, y.KNOWN[0]), receipt)
        old = y.i.posterior(data, frame, table, c.PRIOR, v, receipt)
        for a, b in zip(test, old, strict=True):
            torch.testing.assert_close(a, b)
