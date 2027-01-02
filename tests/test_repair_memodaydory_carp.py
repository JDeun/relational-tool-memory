import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_carp as c
import torch

b = c.b


class Mark(unittest.TestCase):
    def test_edges(self):
        x = torch.tensor([-1.0, -0.75, 0.0, 0.75, 1.0], dtype=c.DT)
        for sign in (-1.0, 1.0):
            m = torch.full_like(x, sign)
            y, fail, bad = c.encode(x, m, 1, c.DT)
            self.assertEqual(fail.tolist(), [True, False, False, False, True])
            self.assertFalse(bool(bad.any()))
            read, restored = c.decode(y[~fail], 1)
            self.assertTrue(torch.equal(m[~fail], read))
            self.assertTrue(torch.equal(x[~fail], restored))

    def test_rounding(self):
        x = torch.tensor([1 / 4096], dtype=c.DT)
        y, fail, bad = c.encode(x, torch.ones_like(x), 1, torch.bfloat16)
        self.assertFalse(bool((fail | bad).any()))
        bit, back = c.decode(y, 1)
        self.assertEqual(bit.item(), 1)
        self.assertEqual(back.item(), 0.0)

    def test_storage_underflow(self):
        x = torch.tensor([0.0], dtype=c.DT)
        _, fail, bad = c.encode(x, torch.ones_like(x), 1e-50, torch.float32)
        self.assertFalse(fail.item())
        self.assertTrue(bad.item())

    def test_guard(self):
        with self.assertRaises(ValueError):
            c.encode(torch.zeros(1), torch.ones(1), 0, c.DT)

    def test_marked(self):
        stack = c.t.make(369711)
        data = b.Reports(
            torch.tensor([16, 19]),
            torch.tensor([[4, 7, 6, 12, 9, 8, 7], [5, 8, 6, 13, 9, 4, 5]]),
            torch.tensor([-1.0, 1.0], dtype=c.DT),
        )
        reg = torch.ones(9, dtype=c.DT)
        w = torch.arange(8, dtype=c.DT) / 10
        ordinary = c.replay(stack, data)
        actual = c.replay(stack, data, reg, w, "marked")
        external = c.replay(stack, data, reg, w, "direct")
        self.assertTrue(bool(actual.admitted.all()))
        self.assertEqual(actual.stats["writes"], 6)
        self.assertEqual(actual.stats["restores"], 6)
        self.assertEqual(actual.stats["bit_errors"], 0)
        for left, right in zip(actual.trace, ordinary.trace, strict=True):
            torch.testing.assert_close(left, right, atol=1e-10, rtol=0)
        torch.testing.assert_close(
            actual.relation, external.relation, atol=1e-10, rtol=0
        )
        self.assertGreater(c.peak(actual.relation - ordinary.relation), 1e-7)
        dropped = c.replay(stack, data, reg, w, "marked", 1e-60)
        self.assertFalse(bool(dropped.admitted.any()))
        self.assertEqual(dropped.stats["bound_reject"], 2)
        self.assertEqual(dropped.stats["extra_post_mlp"], 0)
        self.assertEqual(c.comparison(dropped, ordinary)["rows"], 0)

    def test_rejection_is_a_miss(self):
        y = torch.tensor([1.0, -1.0])
        result = c.grade(
            {"multi": y, "direct": y},
            {
                "multi": torch.tensor([True, False]),
                "direct": torch.tensor([True, True]),
            },
            y,
        )
        self.assertEqual(result["multi"]["hits"], 1)
        self.assertEqual(result["multi"]["rejected"], 1)
        self.assertEqual(result["direct"]["lost"], 1)

    def test_calibration(self):
        stack = c.t.make(369713)
        data = b.Reports(
            torch.tensor([21, 21, 22, 22]),
            torch.tensor([[4, 7, 7, 12], [5, 4, 4, 13], [6, 4, 4, 12], [7, 8, 8, 13]]),
            torch.ones(4, dtype=c.DT),
        )
        y = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=c.DT)
        reg = c.calibrate(stack, data, y)
        sign = b.classify(c.design(stack, data) @ reg)
        self.assertTrue(torch.equal(sign * b.question(data), y))

    def test_tiny_heads(self):
        stack = c.t.make(369715)
        d, y = c.sample(369716, 6, 16, torch.tensor(c.RATES))
        v, z = c.sample(369717, 4, 20, torch.tensor(c.RATES))
        reg = c.calibrate(stack, d, y)
        tx = c.prepare(stack, d, reg), y
        vx = c.prepare(stack, v, reg), z
        with patch.object(b, "CHECKPOINTS", (1, 2)):
            for mode in ("single", "multi", "base"):
                fit, details = c.fit_head(stack.nets[1], tx, vx, mode, 369718)
                self.assertIn(details["chosen"], (1, 2))
                self.assertAlmostEqual(
                    float(fit.write.norm()), 0 if mode == "base" else 2
                )
                if mode == "single":
                    self.assertEqual(int(fit.write.count_nonzero()), 1)
