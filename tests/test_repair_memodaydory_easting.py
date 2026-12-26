import unittest

import rtm_repair_memodaydory_easting as e
import torch


class EastingTest(unittest.TestCase):
    def test_restoration(self):
        x = torch.tensor([1, 1])
        y = torch.tensor([0, 1])
        valid = torch.tensor([True, False])
        self.assertTrue(e.changes([x, y, x, y], valid).equal(valid))
        with self.assertRaises(ArithmeticError):
            e.changes([x, y, y, y], valid)
        with self.assertRaises(ArithmeticError):
            e.changes([x, y, x, y], ~valid)

    def test_row_win(self):
        trace = torch.zeros(1, 3, dtype=torch.long)
        miss = torch.tensor([[False]])
        hit = ~miss
        row = e.record((trace, miss, miss), (trace, miss, hit))
        self.assertEqual(row[0, -4:].tolist(), [1, 0, 1, 0])

    def test_disabled(self):
        log = torch.tensor([[[[0, 0], [1, 1]], [[1, 0], [0, 1]]]])
        freq = e.b.k.counts(log)
        base = freq.new_zeros(7, 4)
        x = e.b.prior_features(freq, freq.new_zeros(1, 4), "F")
        fit = {
            "base": {"six": base},
            "models": {
                "matrix": {
                    "theta": None,
                    "gates": {"F": {"before": freq.new_zeros(x.size(1) + 1)}},
                }
            },
        }
        result = e.snapshot(None, log, fit, "F")
        self.assertNotIn("state", result)
        self.assertTrue(result["base"].equal(result["result"]))

    def test_padding(self):
        log = torch.tensor([[[[0, 1], [1, 1]], [[0, 0], [0, 0]]] * 4])
        net = e.g.network(33)
        freq = e.b.k.counts(log)
        base = freq.new_zeros(7, 4)
        x = e.b.prior_features(freq, freq.new_zeros(1, 4), "F")
        theta = torch.arange(1, 117, dtype=torch.double).sin()
        w = freq.new_zeros(x.size(1) + 1)
        w[-1] = 1
        fit = {
            "base": {"six": base},
            "models": {"matrix": {"theta": theta, "gates": {"F": {"before": w}}}},
        }
        reference = e.snapshot(net, log, fit, "F")
        for size in (1, 2, 8, 17, 24, 48, 128, 149, 151):
            packed = e.snapshot(net, log.repeat(size, 1, 1, 1), fit, "F")
            fixed = e.snapshot(net, log.repeat(size, 1, 1, 1), fit, "F", True)
            for key, v in reference.items():
                self.assertTrue(packed[key].equal(fixed[key]))
                torch.testing.assert_close(
                    v.expand_as(packed[key]), packed[key], rtol=0, atol=1e-12
                )
