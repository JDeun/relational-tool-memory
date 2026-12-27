"""Hand examples for conditional masses, ties, and mean imputation."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_razorbill as s


class Razorbill(unittest.TestCase):
    def test_strict_crossing_both_directions(self):
        rising = s.split((32, 0), (0, 32))
        falling = s.split((0, 32), (32, 0))
        self.assertEqual((rising.boundary, falling.boundary), (17, 16))
        self.assertEqual(rising.mask(), ((1 << 16) - 1) << 17)
        self.assertEqual(falling.mask(), (1 << 16) - 1)
        self.assertEqual(s.integrate(rising, s.prefix([1] * 33)), (800, 528))
        self.assertEqual(s.integrate(falling, s.prefix([1] * 33)), (800, 528))
        self.assertEqual(s.split((12, 12), (44, 44)).mask(), 0)
        self.assertEqual(s.split((0, 0), (0, 32)).boundary, 1)
        self.assertEqual(s.split((0, 32), (0, 0)).boundary, 32)
        with self.assertRaises(ValueError):
            s.split((0, 1), (1, 0))

    def test_deterministic_commands_and_asymmetric_channel(self):
        # A=0 and B=1. A source report is positive at rates 3/16 and 7/16.
        row = s.joint(4, 0, 0, (0, 4), (3, 7), 32)
        self.assertEqual(row[0], [s.DEN // 2] * 2)
        self.assertEqual(row[2], [3 * s.DEN // 32, 7 * s.DEN // 32])
        self.assertEqual(row[4], [s.DEN // 16] * 2)
        self.assertEqual(row[6], [7 * s.DEN // 16] * 2)
        self.assertEqual(row, s.joint(4, 1, 4, (0, 4), (3, 7), 0))
        self.assertEqual(s.joint(4, 1, 4, (4, 0), (3, 7), 0)[2], row[2][::-1])

    def test_soft_finish_and_no_probe_preference(self):
        row = s.joint(4, 1, 0, (3, 4), (13, 3), 16)
        # The selected bit is positive with probability 1/4, so p=13/16.
        self.assertEqual(row[0], [3 * s.DEN // 16, 13 * s.DEN // 16])
        values = s.exhaustive([row], [1])
        self.assertEqual(s.choose(values), 0)
        self.assertEqual(values[1:], (values[0] - s.FEE,) * 3)
        self.assertEqual(s.choose([5, 5, 5, 5]), 0)

    def test_endpoint_mixture_needs_future_decisions(self):
        lo = s.joint(4, 0, 0, (0, 4), (1, 15), 0)
        hi = s.joint(4, 0, 0, (0, 4), (1, 15), 32)
        cuts = [s.split(a, b) for a, b in zip(lo, hi, strict=True)]
        weights = [1] + [0] * 31 + [1]
        net, proxy = s.compressed(cuts, s.prefix(weights))
        self.assertEqual(net, s.exhaustive([lo, hi], [1, 1]))
        self.assertEqual(s.choose(net), 1)
        self.assertEqual(s.choose(proxy), 0)
        self.assertEqual(F(net[1], 2 * s.DEN), F(61, 64))
        self.assertEqual(F(net[0], 2 * s.DEN), F(3, 4))
        self.assertEqual(
            proxy,
            tuple(
                2 * v
                for v in s.exhaustive([s.joint(4, 0, 0, (0, 4), (1, 15), 16)], [1])
            ),
        )

    def test_interior_point_with_opposite_signal(self):
        args = (3, 1, 2, (1, 4), (13, 3))
        cuts = [
            s.split(a, b)
            for a, b in zip(s.joint(*args, 0), s.joint(*args, 32), strict=True)
        ]
        weights = [0] * 33
        weights[5], weights[23] = 2, 1
        exact, proxy = s.compressed(cuts, s.prefix(weights))
        self.assertEqual(
            exact, s.exhaustive([s.joint(*args, 5), s.joint(*args, 23)], [2, 1])
        )
        self.assertEqual(proxy, s.exhaustive([s.joint(*args, 11)], [3]))


if __name__ == "__main__":
    unittest.main()
