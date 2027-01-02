import unittest

import rtm_repair_memodaydory_teal as t
import torch
from rtm_repair_memodaydory_model import Dory


class Toy:
    norm = Dory.norm

    def __init__(self):
        self.c = {"rms_norm_eps": 0.25}


class TealTest(unittest.TestCase):
    def test_linear_fit_and_delayed_bit(self):
        x = torch.tensor([[1, 0, 1], [0, 2, 1]], dtype=t.DT)
        labels = torch.tensor([-1, 1], dtype=t.DT)
        projection = x @ t.fit(x, labels)
        self.assertTrue(torch.equal(projection.sign(), labels))
        self.assertLess(float((projection - labels).abs().max()), 1e-14)

    def test_unit_direction_and_grid(self):
        self.assertEqual(float(t.D @ t.D), 1.0)
        ts = [s for values in t.BANDS.values() for s in values]
        self.assertEqual(len(set(ts)), 38)
        self.assertEqual(set(ts), {-x for x in ts})
        self.assertEqual(max(ts), 0.5)

    def test_along_direction(self):
        net = Toy()
        y = torch.stack((t.D, -t.D))
        offset = torch.tensor([[-1, 1]], dtype=t.DT)
        values = t.scores(net, y, offset, t.read(net, y))
        self.assertAlmostEqual(float(values["actual"][0, 0]), -(2**0.5))
        self.assertAlmostEqual(float(values["actual"][0, 1]), 2**0.5)
        self.assertEqual(int(values["removed"].count_nonzero()), 0)
        self.assertTrue(torch.allclose(values["direct"], values["actual"]))

    def test_moving_and_fixed_neutral_differ(self):
        net = Toy()
        y = torch.stack((t.D, -t.D))
        offset = torch.tensor([[-0.25, 0.25]], dtype=t.DT)
        values = t.scores(net, y, offset, torch.zeros(2, dtype=t.DT))
        stats = t.audit(values, offset.sign())
        self.assertEqual(stats["actual_fail"], 0)
        self.assertEqual(stats["direct_fail"], 0)
        self.assertEqual(stats["reverse_fail"], 0)
        self.assertEqual(stats["fixed_fail"], 2)
        self.assertEqual(stats["removed_nonzero"], 0)

    def test_derivative_bound_at_zero(self):
        y = torch.zeros((2, 4), dtype=t.DT)
        minimum = t.derivative_floor(y, 0.25)
        self.assertAlmostEqual(float(minimum.min()), 0.25 / (0.25 + 0.0625) ** 1.5)
        with self.assertRaises(ValueError):
            t.derivative_floor(y, 0.0)

    def test_counts_include_exact_ties(self):
        net = Toy()
        y = torch.ones((2, 4), dtype=t.DT)
        offset = torch.zeros((1, 2), dtype=t.DT)
        values = t.scores(net, y, offset, t.read(net, y))
        stats = t.audit(values, torch.ones_like(offset))
        combined = t.reduce_rows([stats, stats])
        self.assertEqual(combined["actual_zero"], 4)
        self.assertEqual(combined["actual_fail"], 4)
        self.assertEqual(combined["actual_margin"], 0)
