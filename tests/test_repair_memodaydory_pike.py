import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_pike as p
import torch

b = p.b


class Renewal(unittest.TestCase):
    def test_frame(self):
        q = torch.tensor(
            [[1.0, 1.0, 1.0], [-3.0, 2.0, 1.0], [0.6, 0.8, 0.0], [0.0, 0.0, 0.0]],
            dtype=p.DT,
        )
        a = torch.tensor([-2.0, 0.4, -0.3, 0.0], dtype=p.DT)
        tangent = p.tangent(q)
        torch.testing.assert_close(tangent.norm(dim=1), torch.ones_like(a))
        torch.testing.assert_close((q * tangent).sum(1), torch.zeros_like(a))
        torch.testing.assert_close(p.decode(tangent * a[:, None]), a)

    def test_collapse(self):
        self.assertEqual(p.unit(torch.zeros((1, 3))).tolist(), [[0, 0, 0]])

    def test_calibration(self):
        tokens = torch.tensor(
            [[4, 7, 7, 12], [5, 6, 7, 13], [6, 7, 7, 12], [7, 6, 7, 13]]
        )
        data = b.Reports(torch.arange(4), tokens, torch.tensor([1.0, 1.0, -1.0, -1.0]))
        target = torch.tensor([-1.0, 1.0, -1.0, 1.0])
        self.assertEqual(p.calibration(data, target).tolist(), [1, 1, -1, -1])

    def test_physical_and_scalar(self):
        stack = p.t.make(369411)
        data = b.Reports(
            torch.tensor([16, 19]),
            torch.tensor([[4, 7, 6, 12, 9, 8, 7], [5, 8, 6, 13, 9, 4, 5]]),
            torch.tensor([-1.0, 1.0], dtype=p.DT),
        )
        fit = b.Fit(
            torch.arange(9, dtype=p.DT) / 10,
            torch.arange(18, dtype=p.DT).reshape(2, 9) / 9,
        )
        base, _ = p.replay(stack, data, None, "base")
        write, cost = p.replay(stack, data, fit, "aligned")
        direct, _ = p.replay(stack, data, fit, "direct")
        reset, extra = p.replay(stack, data, fit, "aligned", True)
        for x, y in zip(write, direct, strict=True):
            torch.testing.assert_close(x, y, atol=1e-10, rtol=0)
        for key in ("h3", "h4", "state4", "tail4"):
            torch.testing.assert_close(
                getattr(write, key)[:, :3],
                getattr(base, key)[:, :3],
                atol=1e-10,
                rtol=0,
            )
        self.assertGreater(
            float((write.state2[:, 0] - base.state2[:, 0]).abs().max()), 1e-6
        )
        self.assertGreater(float((write.h3[:, 3] - base.h3[:, 3]).abs().max()), 1e-7)
        torch.testing.assert_close(write.h4[:, 3], reset.h4[:, 3])
        for x, y in zip(reset, base, strict=True):
            torch.testing.assert_close(x[:, 4:], y[:, 4:], atol=1e-10, rtol=0)
        for k in ("read2", "advance2", "advance4", "mlp3"):
            self.assertEqual(extra[k] - cost[k], 1)

    def test_prepared_equals_native(self):
        stack = p.t.make(369412)
        data, _ = p.sample(369413, 4, 16, torch.tensor(p.RATES))
        fit = b.Fit(
            torch.tensor([1.0, -1.0, 0.0, 1.0, 2.0, 1.0, -2.0, 0.4, -0.2], dtype=p.DT),
            torch.ones(2, 9, dtype=p.DT),
        )
        prepared = b.prepare(stack, data)
        for mode in p.TRAINED:
            features = p.features(data, prepared, mode)
            trace, _ = p.replay(stack, data, fit, mode)
            logits = p.training_logits(stack.nets[1], fit, features)
            torch.testing.assert_close(
                logits, b.logit(fit, trace.h3[:, 3], data), atol=1e-10, rtol=0
            )

    def test_train_tiny(self):
        stack = p.t.make(369414)

        def split(seed, lo):
            data, y = p.sample(seed, 4, lo, torch.tensor(p.RATES))
            return data, y, b.prepare(stack, data)

        tx, vx = split(369415, 16), split(369416, 20)
        with patch.object(b, "CHECKPOINTS", (1, 2)):
            fit, selection = p.learn(stack.nets[1], tx, vx, 369417, "aligned")
            self.assertIn(selection["chosen"], (1, 2))
            self.assertTrue(bool(torch.isfinite(fit.write).all()))

    def test_invalid_reset(self):
        with self.assertRaises(ValueError):
            p.replay(None, None, None, "norm", True)
