"""Hand examples for separate evidence switches."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_boomkin as m


@unittest.skipIf(torch is None, "torch")
class Boomkin(unittest.TestCase):
    def test_patterns(self):
        a = torch.tensor([[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
        d = torch.tensor([[1.0, -1.0, 1.0, -0.2, 1.0, -1.0]])
        e = torch.tensor([[-1.0, 1.0, 1.0, -0.2, -4.0, -1.0]])
        out = m.patterns((a, d, e, d + e - a), a < 0)
        self.assertEqual(
            out,
            {
                "skipOnly": 1,
                "internalOnly": 1,
                "either": 1,
                "bothNeeded": 1,
                "unchanged": 2,
                "opposedWithoutNetChange": 1,
                "nonadditiveDecisions": 3,
            },
        )

    def test_read_expansion(self):
        v = torch.eye(2, dtype=torch.float64)[None]
        head = v.new_tensor([-2.0, 1.0, 1.0, -0.25])
        grid, error, interaction = m.score_grid((v, -v), (v, -v), head)
        self.assertLess(error, 1e-12)
        self.assertLess(interaction, 1e-12)
        self.assertTrue(torch.equal(grid[0], -grid[3]))
        self.assertTrue(torch.equal(grid[1], -grid[2]))
        with self.assertRaises(ValueError):
            m.score_grid((v * 2, -v), (v, -v), head)

    def test_stale_and_repaired(self):
        original = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
        revised = torch.ones_like(original)
        mask = original < 0
        truth = original.clone()
        truth[0, 1] = 1
        out = m.change(original, revised, original, truth, mask)
        self.assertEqual(
            [
                out[k]
                for k in ("required", "movedRequired", "unwanted", "fixed", "lost")
            ],
            [1] * 5,
        )
        self.assertEqual(out["newHits"], out["staleHits"] + out["fixed"] - out["lost"])
        with self.assertRaises(ArithmeticError):
            m.change(original, revised, original, truth, ~mask)
