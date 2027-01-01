import unittest

import rtm_repair_memodaydory_winterpineibis as own
import torch


class TestMemory(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(428366001, 428366002))
        log = z["interaction"]
        self.assertEqual(log["name"], "independent_bits")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]

            def pair(key, other, end=20, i=i, p=p):
                torch.testing.assert_close(
                    torch.tensor(p[key][i][:end], dtype=torch.float64),
                    torch.tensor(p[other][i][:end], dtype=torch.float64),
                    atol=1e-10,
                    rtol=0.0,
                )

            pair("triplet", "triplet_check")
            pair("triplet", "neutral", t + 2)
            pair("triplet", "instant", t + 3)
            pair("triplet", "first_only", t + 3)
            pair("no_first", "neutral", t + 3)
            if i // 2 % 2:
                pair("triplet", "neutral")
            if not z["damage"][i]:
                pair("triplet", "repair_triplet")
            signals = log["signals"]
            for k in range(t + 1, 20):
                for name in ("opposite_bits", "same_bits"):
                    pair("triplet", name, t + 2)
                for goal, lo, hi, theta in zip(
                    *(signals[name][i][k] for name in ("goal", "lo", "hi", "theta")),
                    strict=True,
                ):
                    for x, l, h, y in zip(goal, lo, hi, theta, strict=True):
                        self.assertAlmostEqual(y, max(l, min(h, x)))

    def test_two_slices(self):
        rng = torch.Generator().manual_seed(466205)
        goal = torch.rand((256, 2, 2), generator=rng, dtype=torch.float64) - 0.5
        low = -torch.rand(goal.shape, generator=rng, dtype=torch.float64) * 0.25
        high = torch.rand(goal.shape, generator=rng, dtype=torch.float64) * 0.25
        methods = [own.Free(), own.Common(), own.base.Signed()]
        values = [m.coefficients(goal, low, high) for m in methods]

        def loss(t):
            return (t - goal).square().sum(-1)

        for x in values:
            self.assertTrue((x <= high).all() and (x >= low).all())
            self.assertTrue((loss(values[0]) <= loss(x) + 1.0e-14).all())
        self.assertTrue(torch.equal(values[1][..., 0], values[1][..., 1]))
        self.assertTrue(torch.equal(values[2][..., 0], -values[2][..., 1]))
