import unittest

import rtm_repair_memodaydory_bluegill as b
import torch
from torch.nn import functional as F


class Learning(unittest.TestCase):
    def test_audit(self):
        with self.assertRaises(ValueError):
            b.audit([2205891, 2205894])
        self.assertEqual(len(b.audit([2205880])[0]), 5)

    def test_trials(self):
        log = b.episodes(3901021, 23, False)
        self.assertIsNone(log.world)
        self.assertEqual(int(b.counts(log).sum()), 23)
        with self.assertRaises(ValueError):
            b.counts(b.episodes(3901022, 5, True))

    def test_compact_loss(self):
        log = b.Trials(
            torch.tensor([0, 0, 0, 2, 58, 63]),
            torch.tensor([1, 1, -1, 1, -1, -1]),
            None,
        )
        s = torch.linspace(-1, 1, 64, dtype=b.t.DT).reshape(16, 4)
        self.assertAlmostEqual(
            float(b.loss(s, b.counts(log))),
            float(F.softplus(-s.flatten()[log.row] * log.target).mean()),
        )

    def test_shapes(self):
        self.assertEqual(
            b.readout(None, "output", torch.zeros(81, dtype=b.t.DT), None).shape,
            (16, 4),
        )
        self.assertEqual(b.decision(b.CROSS)[-1].tolist(), [-1, -1, 1, 1])

    def test_order(self):
        log = b.Trials(
            torch.tensor([0, 0, 1]), torch.tensor([1, -1, 1]), torch.tensor([-1, 1, 1])
        )
        res = b.evaluate(log, {"chosen": torch.ones(16, 4), "off": -torch.ones(16, 4)})
        self.assertEqual((res["off"]["fixed"], res["off"]["lost"]), (2, 1))

    def test_native_gradient(self):
        b.t.setup()
        stack = b.t.make(3901023)
        before = tuple(z.state.clone() for z in stack.prev)
        theta = torch.linspace(-0.03, 0.08, 81, dtype=b.t.DT, requires_grad=True)
        s = b.readout(stack, 2, theta, None)
        grad = torch.autograd.grad(s.square().sum(), theta)[0]
        self.assertGreater(float(grad[:72].abs().sum()), 0)
        self.assertTrue(
            torch.allclose(s, b.readout(stack, 2, theta, None, "direct"), atol=1e-8)
        )
        self.assertTrue(
            all(
                torch.equal(z.state, v) for z, v in zip(stack.prev, before, strict=True)
            )
        )
