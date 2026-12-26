import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_fallback as m
import torch


class FallbackTest(unittest.TestCase):
    def test_bounds_and_restore(self):
        a = torch.tensor([0.1, 0.5, 0.8, 0.5])
        p = torch.tensor([0.9, 0.1, 0.2, 0.5])
        x = torch.zeros(4, 106)
        x[:, 0] = torch.tensor([2.0, -1.0, 0.5, 0.3])
        model = m.FirstFallback(torch.ones(106))
        pred, rate = model(a, p, x)
        torch.testing.assert_close(pred, torch.tensor([0.9, 0.5, 0.5, 0.5]))
        torch.testing.assert_close(rate, torch.tensor([1.0, 0.0, 0.5, 0.3]))
        with self.assertRaises(ValueError):
            model(a, p, x[:, :-1])

    def test_cues(self):
        x = torch.rand(4, 5, dtype=torch.float64)
        torch.testing.assert_close(m.cues(*x), m.cues(*(1 - x)))
        z = m.cues(x[1], *x[1:])
        self.assertFalse(z[:, :3].any())

    def test_holdout(self):
        s = m.Study(0, None, None, None, None, None)
        for i in range(4):
            for j in range(4):
                if j != i:
                    s.seen[i, :, j] = 5
        s.check(True)
        s.seen[0, 1, 0] = 1
        with self.assertRaises(AssertionError):
            s.check(True)

    def test_padding(self):
        x = torch.randn(3, 5, 54)
        ctx = torch.randn(3, 5, 4)
        views = list(m.variants(x, [x] * 4, ctx))
        self.assertEqual(len(views), 6)
        self.assertTrue(torch.equal(views[0][..., :58], views[-1][..., :58]))
        self.assertFalse(views[-1][..., 58:].any())
        self.assertTrue(torch.equal(views[0][..., 58:], x[..., 6:]))

    def test_reuse(self):
        active = np.ones((1, 4), bool)
        rate = np.array([[1.0, 0.0, 1.0, 0.4]])
        np.testing.assert_allclose(
            m.tally(np.ones((1, 4)), rate, active, np.arange(1, 4)),
            [4, 2, 1, 2.4, 2, 2],
        )

    def test_anchor_rebuild(self):
        rng = np.random.default_rng(5520)
        original, revised = map(torch.from_numpy, rng.normal(size=(2, 3, 9, 16)))
        ix = np.array([0, 1, 4, 8, 3, 3, 0, 2])
        common = torch.from_numpy(rng.random((3, 8, 6)))
        changes = torch.from_numpy(rng.normal(size=(3, 8, 3)))
        raw = m.readout(original, revised, ix, common)
        design = m.r.base.PairedRevision.design(
            common, changes, original[:, ix], revised[:, ix]
        )
        base = raw * changes[..., 2:]
        torch.testing.assert_close(design[..., -54:], base, rtol=0, atol=0)
        q, u, v = rng.random((3, 3, 8))
        bd = torch.from_numpy(rng.normal(size=12))
        br = torch.from_numpy(rng.normal(size=54))
        direct = torch.from_numpy(rng.normal(size=(3, 8, 12)))
        pred = m.anchor(q, u, v, direct, base, bd, br)
        c = q + 0.1 * (np.clip(q + direct.numpy() @ bd.numpy(), 0, 1) - q)
        candidate = np.clip(q + design[..., -54:].numpy() @ br.numpy(), 0, 1)
        target = m.r.old.choices(
            c, m.r.old.old.minimax_revision(q, candidate, u, v), u, v
        )[..., 0]
        np.testing.assert_allclose(pred, target, rtol=0, atol=1e-12)

    def test_solve_zero_target(self):
        stats = np.zeros((4, 6, 106, 107))
        self.assertFalse(m.solve(stats).any())
        stats[2, 0, 4, 4] = np.nan
        with self.assertRaises(ValueError):
            m.solve(stats)
