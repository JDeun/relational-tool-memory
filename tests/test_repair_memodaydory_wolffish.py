import unittest

import rtm_repair_memodaydory_wolffish as w
import torch


class Check(unittest.TestCase):
    def test_transition(self):
        for size in (4, 16, 64):
            self.assertAlmostEqual((1 - 2 * w.hazard(size)) ** (64 // size), 0.75)

    def test_empty(self):
        z = torch.zeros(3, 2, dtype=torch.long)
        p = torch.full((2, 8), 0.125, dtype=w.D)
        log = w.b.Records(z, z)
        self.assertAlmostEqual(w.m.sigmoid(w.advance(0.0, log, p, "joint", 4)), 0.5)
        self.assertAlmostEqual(
            w.advance(0.4, log, p, "joint", 64), w.m.transition(0.4, log, p, "filter")
        )

    def test_future(self):
        priors = torch.tensor([[1] * 8, [4, 0, 0, 0, 0, 0, 0, 4]], dtype=w.D) / 8
        q = torch.tensor([[1.0, -0.5], [0.8, 0.9]], dtype=w.D).repeat(4, 1)
        ids = torch.arange(8)
        noise = torch.zeros(8, 2, dtype=torch.long)
        first = w.predict(q, priors, ids, noise, "joint", 2)
        noise[4:] = 1
        second = w.predict(q, priors, ids, noise, "joint", 2)
        for i in range(3):
            self.assertTrue(torch.equal(first[i][:4], second[i][:4]))

    def test_mini(self):
        with torch.no_grad():
            result = w.study(
                w.schedule(9403201, 1)[0],
                0.2,
                0.65,
                tr=15,
                va=8,
                cal=18,
                block=2,
                arms={"joint16": ("joint", 16), "recent": ("recent", 16)},
            )
        self.assertEqual(sum(result["diff"].values()), 0)
        for phase in ("window", "full"):
            self.assertEqual(result[phase]["recent"]["trust"], 1.0)
            self.assertEqual(result[phase]["joint16"], result[phase]["direct"])
