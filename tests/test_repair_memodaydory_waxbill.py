import unittest

import rtm_repair_memodaydory_waxbill as w
import torch


class Overlap(unittest.TestCase):
    def test_rounded_radius(self):
        a = torch.tensor([1.0, 1.0, 1.0], dtype=w.k.DT)
        b = torch.tensor([-(2.0**-60), 0, 2.0**-60], dtype=w.k.DT)
        self.assertTrue(bool(((a - b) == 1.0).all()))
        self.assertEqual(w.bounded(a, b, 1.0).tolist(), [False, True, True])

    def test_equal(self):
        d = w.diagnose(torch.tensor([0.0, -0.0, 1.0, 1.25], dtype=w.k.DT).view(4, 1, 1))
        self.assertEqual(d["zero"], {"pairs": 2, "heads": [1], "overlap": 1})

    def test_split_heads(self):
        x = torch.tensor([[0, 0], [0, 1], [1, 1], [0, 1]], dtype=w.k.DT)
        out = w.diagnose(x[..., None])["zero"]
        self.assertEqual(out["heads"], [1, 1])
        self.assertEqual(out["overlap"], 0)

    def test_limits(self):
        a = w.classify([{"pairs": 4, "overlap": 3, "heads": [4, 3]}])
        self.assertEqual((a["max_hits"], a["max_both"]), (5, 1))

    def test_invalid(self):
        x = torch.tensor([float("nan")])
        with self.assertRaises(ValueError):
            w.bounded(x, x, 0.0)
