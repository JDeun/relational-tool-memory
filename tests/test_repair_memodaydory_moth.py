import unittest

import rtm_repair_memodaydory_moth as m
import torch


class Simplex(unittest.TestCase):
    def test_indices(self):
        p = torch.eye(8, dtype=m.DT)
        for mode in m.MODES:
            z, i = m.pack(p, torch.float32, mode)
            torch.testing.assert_close(m.unpack(z, i), p)

    def test_rounding(self):
        x = torch.tensor([[0.25] * 4 + [0.001] * 3], dtype=torch.float16)
        self.assertLess(float(m.unpack(x, None)[0, 7]), 0)

    def test_sign(self):
        self.assertEqual(m.label(torch.eye(2, dtype=m.DT)).tolist(), [1, -1])
        self.assertEqual(m.label(torch.ones(1, 8, dtype=m.DT)).item(), 0)

    def test_round_trip(self):
        x = m.normalize(torch.arange(1, 25, dtype=m.DT).reshape(3, 8))
        for mode in m.MODES:
            v, q = m.pack(x, m.DT, mode)
            torch.testing.assert_close(m.unpack(v, q), x)
