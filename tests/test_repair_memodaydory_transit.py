import unittest

import rtm_repair_memodaydory_transit as t
import torch


class TransitTest(unittest.TestCase):
    def test_ties(self):
        vals = torch.tensor([-1 / 2, -1 / 9, 0, 1 / 9, 1 / 2], dtype=torch.double)
        y = t.gains(vals)
        self.assertEqual(t.choose(y, 0, "F").tolist(), [1, 0, 0, 0, 2])
        self.assertEqual(t.choose(y, 0, "joint").tolist(), [1, 0, 0, 0, 2])
        self.assertEqual(t.choose(y, 0.08, "F").tolist(), [1, 1, 0, 2, 2])
        self.assertEqual(t.choose(y, 1, "joint").tolist(), [1] * 5)
        torch.testing.assert_close(y, t.center(y + 3))

    def test_paths(self):
        p = torch.tensor([[[1, 7], [8, 0]], [[7, 0], [1, 8]], [[1, 7], [8, 7]]])
        got = t.trace(
            torch.tensor([2, 0, 2]), p, torch.tensor([True, True, False]), "joint"
        )
        self.assertEqual(got.tolist(), [[3, 1, 2], [3, 2, 1], [1, 1, 0]])

    def test_tree(self):
        for kind in t.KINDS:
            for q in (0, 0.08, 0.875, 1):
                t.verify(
                    torch.tensor(
                        [-1, -0.5, -1 / 9, 0, 1 / 9, 0.5, 1], dtype=torch.double
                    ),
                    q,
                    kind,
                )
