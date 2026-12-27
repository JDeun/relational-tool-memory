import unittest

import rtm_repair_memodaydory_corncrake as c
import torch


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class Hand(unittest.TestCase):
    def test_projection_and_cross_term(self):
        # (3, 4) + (-3, 2) = (0, 6), with s.d = -1.
        s, d = tensor([[3, 4]]), tensor([[-3, 2]])
        anchors, w = tensor([[1, 0], [0, 1]]), tensor([4, -1])
        initial = c.prepare(s, d, anchors)
        self.assertEqual(initial.cross.item(), -1)
        self.assertAlmostEqual(initial.read(w).item(), 1.75)
        written = initial.edit(1)
        self.assertEqual(written.squared.item(), 36)
        self.assertEqual(written.cross.item(), 12)
        self.assertEqual(written.read(w).item(), 0)
        self.assertAlmostEqual(written.read(w, frozen=initial.squared).item(), -0.21)
        self.assertEqual(c.mismatches(written.read(w), tensor([-1])), 0)
        self.assertTrue(c.same(initial, written.edit(-1)))
        self.assertTrue(c.same(written, written.edit(-1).edit(1)))

    def test_unadjusted_norm_changes_sign(self):
        initial = c.prepare(
            tensor([[1, 0]]), tensor([[1, 0]]), tensor([[1, 0], [0, 1]])
        )
        w = tensor([1, -5])
        edited = initial.edit(1)
        self.assertEqual(edited.read(w).item(), -0.25)
        self.assertEqual(edited.read(w, frozen=initial.squared).item(), 1.0)
        self.assertEqual(
            c.score(tensor([[0.5, 0]]), tensor([[1, 0], [0, 1]]), w).item(), -0.25
        )

    def test_gate_and_span_replay(self):
        first = tensor([[1, 1]])
        self.assertTrue(torch.equal(c.write(first, first), first))
        h = first[:, None].repeat(1, 16, 1)
        h[:, 2, 0] = 3
        h[:, 8, 1] = 3
        old = h.clone()
        for src in (0, 1):
            row = c.compare(h, src, tensor([[1, 0], [0, 1]]), tensor([1, -0.5]))
            self.assertEqual(row["counts"]["changedScores"], 1)
            self.assertEqual(row["counts"]["signErrors"], 0)
            self.assertLessEqual(row["errors"]["unselected"], c.TOL)
            self.assertTrue(torch.equal(h, old))
