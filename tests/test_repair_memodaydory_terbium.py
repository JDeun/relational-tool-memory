import unittest

import rtm_repair_memodaydory_terbium as tb
import torch


class Terbium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = tb.t.make(1733499)
        cls.delta = torch.arange(24, dtype=tb.DT).reshape(1, 4, 6) / 20

    def test_zero(self):
        f = tb.frame(self.s, 0)
        z = self.delta * 0
        torch.testing.assert_close(tb.predict(f, z, "direct")[0], tb.t.baseline(self.s))

    def test_oldest(self):
        f = tb.frame(self.s, 2)
        torch.testing.assert_close(
            tb.predict(f, self.delta, "direct"),
            tb.predict(f, self.delta),
            rtol=0,
            atol=1e-10,
        )

    def test_derivative(self):
        f = tb.frame(self.s, 4)
        step = 1e-6

        def slope(key):
            return (
                tb.query(f, self.delta * step, key)
                - tb.query(f, -self.delta * step, key)
            ) / (2 * step)

        torch.testing.assert_close(
            slope("direct"), slope("tangent"), rtol=1e-6, atol=1e-9
        )

    def test_independent(self):
        f = tb.frame(self.s, 4)
        d = self.delta.clone()
        d[:, 0] = 0
        torch.testing.assert_close(
            tb.predict(f, d)[:, 1:], tb.predict(f, self.delta)[:, 1:]
        )

    def test_shape(self):
        with self.assertRaises(ValueError):
            tb.frame(self.s, 3)
        with self.assertRaises(ValueError):
            tb.predict(tb.frame(self.s, 4), self.delta[0])
