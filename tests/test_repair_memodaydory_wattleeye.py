import unittest

import rtm_repair_memodaydory_wattleeye as w
import torch


class Checks(unittest.TestCase):
    def setUp(self):
        axes = w.t.geometry(5102199, 30)
        self.data, self.ask, _ = w.t.world(5102198, 9, axes)
        self.frame = w.t.Basis(axes, w.t.normalize(axes.sum(0)))
        p = torch.ones(32, 4, 2, dtype=w.g.D) / 2
        p[:, 0, 0] = 1
        p[:, 0, 1] = 0
        self.table = p, torch.zeros_like(p) + 0.25

    def test_empty(self):
        for q in ("blind", "record", "sample"):
            self.assertEqual(
                w.adapt(self.data, self.ask, self.frame, self.table, q, 0), 0.75
            )
        self.assertEqual(
            w.adapt(self.data, self.ask, self.frame, self.table, "blind", 7), 0.75
        )

    def test_uninformative(self):
        event, err = w.check(self.data, self.ask, self.frame, self.table, 0.5)
        self.assertTrue((event.action == 0).all())
        torch.testing.assert_close(event.source, torch.full_like(event.source, 0.25))
        self.assertLess(err, w.g.TOL)

    def test_orientation(self):
        rev = w.t.Basis(self.frame.axes.flip(0), self.frame.shared)
        old, _ = w.check(self.data, self.ask, self.frame, self.table, 1.0)
        swapped, _ = w.check(self.data, self.ask, rev, self.table, 0.0)
        torch.testing.assert_close(old.score, swapped.score)

    def test_given(self):
        mass, vote = w.folded(self.data, self.frame, self.table, 1.0)
        dots = self.data.x @ self.frame.axes.T
        result = w.read(
            mass, vote, *[torch.zeros(9, dtype=torch.long) for _ in range(2)]
        )
        direct = w.t.directional(
            dots[:, 0, 0], dots[:, 1, 1], w.t.update(dots, self.table[1][:9, 0, 0])
        )
        torch.testing.assert_close(result.score, direct)
