import unittest

import rtm_repair_memodaydory_brolga as b
import torch


class Checks(unittest.TestCase):
    def setUp(self):
        self.h = b.History(
            torch.ones(3, 4, dtype=torch.long),
            torch.tensor([[1, 1, -1], [-1, -1, -1], [1, -1, 1]]),
            torch.zeros(3, dtype=torch.long),
            torch.tensor([1, -1, -1]),
        )

    def test_edits(self):
        for kind in ("direction", "strength"):
            delta = b.changes(self.h, kind)
            dirty = b.apply(self.h, delta)
            self.assertTrue(b.restored(b.apply(dirty, delta), self.h))
            if kind == "direction":
                self.assertTrue(torch.equal(dirty.now, -self.h.now))
            else:
                self.assertEqual(dirty.now.sum(1).tolist(), [3, -1, 3])

    def test_counts(self):
        source = torch.tensor([1, 1, -1])
        pool = b.learn(self.h, source, True)
        self.assertEqual(pool.tolist(), [0.5, 1 / 3])
        coeff = b.learn(self.h, source, False)
        self.assertEqual(
            b.signal(self.h, coeff).tolist(), [0.5, 0.5, 1 / 3, 1 / 3, -0.5, -0.5]
        )

    def test_pair_and_axis(self):
        z = torch.eye(8, dtype=b.g.D)[1]
        batch = b.sample(4401299, 17, z)
        self.assertTrue((batch.conflict.sum(1) == 1).all())
        self.assertTrue(torch.equal(batch.x[::2, 1], batch.x[1::2, 1]))
        self.assertAlmostEqual(b.axis_fit(batch).norm().item(), 1.0)

    def test_count(self):
        old = torch.tensor([True, True, False, False])
        new = ~old
        y = torch.tensor([False, False, False, True])
        self.assertEqual(
            b.contrast(old, new, y, torch.ones_like(y)),
            {"fixed": 3, "lost": 1, "before": 1, "after": 3, "n": 4},
        )
