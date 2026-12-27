import unittest

import rtm_repair_memodaydory_groundjay as g
import torch


class TestPlan(unittest.TestCase):
    def test_shared(self):
        for f in g.CHANNELS.values():
            self.assertEqual(g.likelihood(0, 0, f).tolist(), [1, 1])
            torch.testing.assert_close(g.likelihood(0, 1, f), g.c.LIKE[[1, 0], 1])
            torch.testing.assert_close(
                g.likelihood(2, 1, f) + g.likelihood(1, 2, f), g.likelihood(1, 1, f)
            )
        self.assertGreater(g.likelihood(2, 0, 1 / 16)[0], (1 / 8) ** 2)

    def test_paths(self):
        leaves = g.paths(lambda a, b: a + b < 2)
        self.assertEqual(leaves, {(0, 2): 1, (1, 1): 2, (2, 0): 1})
        # Decide positive after at least one positive report.
        table = {k: (int(k[0] > 0), 0) for k in leaves}
        result = g.integrate(leaves, 0.0, 1, table)
        self.assertEqual(result["checks"], 2)
        self.assertEqual(result["hits"], 63 / 64)
        self.assertEqual(result["net"], -1 / 64)

    def test_folding(self):
        axes = g.t.geometry(7101691, 35)
        frame = g.t.Basis(axes, g.t.normalize(axes.sum(0)))
        data, _, _ = g.t.world(7101692, 5, axes)
        table = (None, torch.full((32, 4, 2), 0.25, dtype=g.g.D))
        prior = torch.arange(1, 9, dtype=g.g.D) / 36
        L = g.likelihood(0, 1, 1 / 16)
        q = g.score(g.fold(data, frame, table, prior), L)
        z = g.c.decision(data, frame, table, prior)
        torch.testing.assert_close(q, z.vote[:, 1].sum(1) / z.mass[:, 1].sum(1))
        self.assertAlmostEqual(g.posterior(prior, L).sum().item(), 1.0)

    def test_eight_law_setup(self):
        axes = g.t.geometry(7101991, 35)
        frame = g.t.Basis(axes, g.t.normalize(axes.sum(0)))
        table = (None, torch.full((32, 4, 2), 0.25, dtype=g.g.D))
        post, provider = g.setup(7101992, 6, axes, frame, table)
        self.assertTrue(callable(provider))
        self.assertEqual(post.shape, (8,))
        self.assertAlmostEqual(post.sum().item(), 1.0)
        self.assertAlmostEqual((post[0] / post[7]).item(), 27.0)
