import unittest

import rtm_repair_memodaydory_lemon as l
import torch


class TestLemon(unittest.TestCase):
    def test_fixed(self):
        op = (
            torch.eye(8, dtype=l.f.DT)
            .reshape(8, 4, 1, 2)
            .repeat(1, 1, 3, 1)
            .reshape(8, 24)
        )
        old = torch.arange(24, dtype=l.f.DT)[None, :] / 16
        m = torch.tensor([[0.0, 0.4, 0.2, 0.0], [0.6, 0.7, 0.1, 0.5]], dtype=l.f.DT)
        for mode in ("fixed", "selected"):
            dest, ids = l.localized(old, op, m, mode == "fixed")
            self.assertEqual(len(set(ids)), 4)
            torch.testing.assert_close(
                (dest - old) @ op.T, torch.zeros(2, 8, dtype=l.f.DT)
            )
            delta, layout = l.write(old, op, m, mode)
            self.assertTrue(
                torch.equal(l.read(old + delta, layout, mode), l.external(m, True))
            )

    def test_zero(self):
        with self.assertRaises(ArithmeticError):
            l.choose(torch.zeros(1, 24), torch.zeros(8, 24))

    def test_direct(self):
        with self.assertRaises(ValueError):
            l.read(None, None, "separate")
