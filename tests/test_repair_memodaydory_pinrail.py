"""Projection identities with rank deficiency and held-out geometry."""

import unittest

import rtm_repair_memodaydory_pinrail as p
import torch
from test_repair_memodaydory_gunport_read import small


class Pinrail(unittest.TestCase):
    def test_copy(self):
        t = torch.arange(-3, 4, dtype=torch.float64)
        d = torch.stack((torch.ones_like(t), t, 1 - t), 1)
        y = torch.sign(t + 0.5)
        w, stats = p.fit(d, d[:, 1:], y)
        self.assertEqual(stats["rank"], 2)
        self.assertLess(stats["residualFraction"], 1e-25)
        out, _ = p.controls(d, d[:, 1:], w)
        torch.testing.assert_close(out["Base"], out["Residual"])
        torch.testing.assert_close(out["Joined"], out["Mapped"])

    def test_new_signal(self):
        d = torch.tensor(
            [[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.float64
        )
        y = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=d.dtype)
        h = (2 * d[:, 1] + y)[:, None]
        w, _ = p.fit(d, h, y)
        torch.testing.assert_close(w.projection[:, 0], d[2] * torch.tensor([0.0, 2.0]))
        out, _ = p.controls(d, h, w)
        self.assertTrue(torch.equal(out["Residual"] > 0, y > 0))
        self.assertTrue((out["Base"] == 0).all())
        with self.assertRaises(ValueError):
            p.fit(d, h[:-1], y)

    def test_previously_unseen_rows(self):
        t = torch.arange(13, dtype=torch.float64)
        d = torch.stack((torch.ones_like(t), t / 7), 1)
        h = torch.stack((t.cos(), t.sin()), 1)
        w, _ = p.fit(d[:9], h[:9], torch.sign(t[:9] - 2.5))
        out, err = p.controls(d[9:], h[9:], w)
        self.assertLess(err, 1e-9)
        self.assertGreater(float((out["Base"] - out["Residual"]).abs().max()), 1e-5)

    def test_replay(self):
        net, v, empty, est, b = small()
        y = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=v.x.dtype
        ).repeat(2, 1)
        weights, _ = p.heads([b], y)
        *_, a, z, m = p.run(net, v, empty, empty, est, weights)
        self.assertEqual(len(m), 16)
        self.assertTrue(torch.equal(a[1]["noWrite"], z[1]["noWrite"]))
        self.assertTrue(torch.equal(a[1]["withoutPrefix"], a[1]["randomPrefix"]))
