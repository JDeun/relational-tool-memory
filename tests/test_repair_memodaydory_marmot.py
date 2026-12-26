import unittest
from types import SimpleNamespace as NS

import rtm_repair_memodaydory_marmot as m
import torch


class Composition(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(
            list(m.segments([0, 1, 6], 9)), [(0, 4, True), (5, 5, False), (6, 8, True)]
        )
        self.assertEqual(list(m.segments([2, 6], 11)), [(2, 9, True), (10, 10, False)])
        with self.assertRaises(ValueError):
            list(m.segments([-1], 4))

    def test_noncommuting(self):
        def frame(k):
            return NS(
                k=torch.tensor([[[k]]], dtype=torch.double),
                d=torch.zeros((1, 1), dtype=torch.double),
                b=torch.ones((1, 1), dtype=torch.double),
                cache=NS(state=torch.zeros((1, 1, 2, 2), dtype=torch.double)),
            )

        got = m.transition([frame([1, 0]), frame([0.5, 0.5])])
        self.assertEqual(got.tolist(), [[[[0, -0.25], [0, 0.75]]]])

    def test_rejected_reuse(self):
        with self.assertRaises(ValueError):
            m.repair(None, m.Saved([1, 4], 8), {2: None, 4: None})
