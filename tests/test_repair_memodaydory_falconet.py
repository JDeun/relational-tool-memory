import unittest

import rtm_repair_memodaydory_falconet as f
import torch


class Checks(unittest.TestCase):
    def test_partition(self):
        key, flip = f.mapping(True)
        self.assertEqual(len(key.unique()), 9)
        self.assertTrue(torch.equal(key, key.flip(0)))
        self.assertTrue(torch.equal(flip, ~flip.flip(0)))

    def test_pooling(self):
        key = torch.tensor([0, 1, 2, 3, 26, 31, 31, 31])
        arm = torch.tensor([0, 1, 2, 3] * 2)
        response = torch.tensor([0, 1, 1, 1, 0, 1, 0, 1])
        source = torch.tensor([0, 1] * 4)
        (p, z), gap = f.tables((key, arm, response, source), "symmetric")
        self.assertLess(gap, 1e-12)
        for j in range(4):
            r = p.flip(0)[:, j]
            m = z.flip(0)[:, j]
            torch.testing.assert_close(p[:, j], r.flip(1) if j == 3 else r)
            torch.testing.assert_close(z[:, j], -(m.flip(1) if j == 3 else m))

    def test_marginal(self):
        obs = tuple(
            torch.tensor(x) for x in [[0, 0, 0], [1, 1, 2], [1, 1, 0], [1, 1, 0]]
        )
        (p, z), gap = f.tables(obs, "shared")
        # Two positive labels, one negative, one prior count for each.
        self.assertAlmostEqual(z[0, 0, 0].item(), 0.2)
        self.assertAlmostEqual(p[0, 1, 1].item(), 0.6 * 0.75 + 0.4 * 0.5)
        self.assertLess(gap, 1e-12)
        self.assertGreater(f.tables(obs, "free")[1], 0)
