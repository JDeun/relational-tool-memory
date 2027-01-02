import unittest

import rtm_repair_memodaydory_ringlet as r
import torch
from rtm_repair_memodaydory_model import Dory


class Toy:
    norm = Dory.norm

    def __init__(self):
        self.c = {"rms_norm_eps": 0.25}


class RingletTest(unittest.TestCase):
    def test_fit_selects_largest_absolute_gap(self):
        points = torch.tensor([[0, 5, 4], [2, -3, 4]], dtype=r.DT)
        labels = torch.tensor([-1, 1], dtype=r.DT)
        rule = r.fit(points, labels)
        self.assertEqual(rule, r.Threshold(1, 1, -1, 8))
        bit, score, slot = r.recover(points[:, None], 0, rule)
        self.assertTrue(torch.equal(bit, labels))
        self.assertEqual(score.tolist(), [-4, 4])
        self.assertEqual(slot, 0)

    def test_read_after_update_and_clamp(self):
        rule = r.Threshold(0, 0, 1, 2)
        tail = torch.tensor([[[1], [1], [-1]], [[1], [1], [1]]], dtype=r.DT)
        for lag in range(5):
            bit, _, slot = r.recover(tail, lag, rule)
            self.assertEqual(slot, max(0, 2 - lag))
            self.assertEqual(bit.tolist(), [-1, 1] if lag < 3 else [-1, -1])
            self.assertEqual(r.identical_pairs(tail), int(lag >= 3))
            tail = torch.cat((tail[:, 1:], -torch.ones_like(tail[:, :1])), 1)

    def test_compare_entire_tail(self):
        tail = torch.zeros((4, 3, 6), dtype=r.DT)
        tail[1, 0, 5] = 1
        self.assertEqual(r.identical_pairs(tail), 1)

    def test_coincident_points_rejected(self):
        with self.assertRaises(ValueError):
            r.fit(torch.zeros((2, 3), dtype=r.DT), torch.tensor([-1, 1]))

    def test_true_target_used_even_if_bit_is_wrong(self):
        net = Toy()
        y = torch.zeros((2, 4), dtype=r.DT)
        labels = torch.tensor([-1, 1], dtype=r.DT)
        bit = torch.ones_like(labels)
        out = r.assess(net, y, r.t.read(net, y), bit, labels, 0.25)
        self.assertEqual(out["n"], 4)
        self.assertEqual(out["disagreement"], 0)
        for name in ("actual", "direct", "scalar"):
            self.assertEqual(out[name + "_fail"], 2)
            self.assertEqual(out[name + "_zero"], 0)
            self.assertLess(out[name + "_margin"], 0)

    def test_zero_margin_fails(self):
        net = Toy()
        y = torch.ones((1, 4), dtype=r.DT)
        truth = torch.ones((1,), dtype=r.DT)
        out = r.assess(net, y, r.t.read(net, y), truth * 0, truth, 0.5)
        self.assertEqual(out["actual_zero"], 2)
        self.assertEqual(out["actual_fail"], 2)
