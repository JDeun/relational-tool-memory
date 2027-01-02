"""Independent counts and balance checks for the second witness panel."""

from collections import Counter
from math import comb
from unittest import TestCase

from rtm_repair_memowitness_second import FIELDS, pairs


def full(a, b):
    return len(range(b, a + 1, b))


def loads(a, b):
    return len(range(0, a, b))


def reference(index, args):
    a, b, c, d, e = args + (0,) * (5 - len(args))
    match index:
        # Radio interferometry
        case 0:
            return a - (b + c), a - b - max(0, a - b - d)
        case 1:
            return full(a, b) - c, full(a - d, b)
        case 2:
            return comb(a - b, 2), sum([c] * a)
        case 3:
            return a - b * ((a - c) // b) - c, divmod(a + d, b)[1]
        # Multibeam bathymetry
        case 4:
            return len(range(0, a + 1, b)), full(a - c, d)
        case 5:
            return a - (c - b), a + b - abs(a - b)
        case 6:
            return divmod(a * b, 2)[0], (a * d - c * d) // 2
        case 7:
            return loads(a * b, c), loads(a, d) + loads(a, d)
        # Seismic reflection
        case 8:
            return full(a, b + c), full(a - d, b)
        case 9:
            return full(a - b, c), full(a, d) + e
        case 10:
            return a * b - b, c + c + d
        case 11:
            return a - (b + c), a - loads(a * (100 - d), 100)
        # Wind farms
        case 12:
            return a - (b + c), a - b - c + min(b, c) - d
        case 13:
            return a - b - max(0, a - b - c), a + (-d)
        case 14:
            return full(a * b, c), sum([full(a, d)] * b)
        case 15:
            return a - c * int(a >= b), a - loads(a, d)
        # Tidal gauges
        case 16:
            return a + (b - c), sum((a, d))
        case 17:
            return full(a - b, c), loads(a, d)
        case 18:
            return a - b - max(0, a - b - c), abs(a - d)
        case 19:
            return full(a, b), full(a - c, b - 1)
        # Glaciology
        case 20:
            return a - (b + c), sum([e] * d)
        case 21:
            return a - (b + c), abs(a - d)
        case 22:
            return full(a - b, c), len(range(e, min(a, d * e) + 1, e))
        case 23:
            return divmod(a * b, 2)[0], a * d - c * d
        # Chromatography
        case 24:
            return a * b - c * b, sum([a] * b) - d
        case 25:
            return full(a - b, c), full(a, c) - d
        case 26:
            return sum([a + c] * b), sum([a] * b) + d
        case 27:
            return divmod(1000 * a, b)[0], 1000 * a // c - 1000
        # Microscopy
        case 28:
            return a + (b - 1) * (a - c), sum([d] * b)
        case 29:
            return len(range(0, a + 1, b)), 1 + loads(a - c, d)
        case 30:
            return full(a, c) * full(b, d), full(a, d) * full(b, c)
        case 31:
            return sum([a] * b) + c, a + sum([a + d] * (b - 1))
    raise IndexError(index)


class MeasurementPairs(TestCase):
    def test_independent_outputs_and_input_contract(self):
        rows = pairs()
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({r[0] for r in rows}), len(rows))
        seen = set()
        balances = [Counter(), Counter()]
        for i, (name, descriptions, tools, h, p, q, expected) in enumerate(rows):
            with self.subTest(name=name):
                self.assertEqual(len(set(descriptions)), 2)
                self.assertTrue(len(h) == len(p) == len(q) in (3, 4, 5))
                direction = []
                for k, x in enumerate((h, p, q)):
                    self.assertNotIn(x, seen)
                    seen.add(x)
                    self.assertTrue(all(type(v) is int and v > 0 for v in x))
                    self.assertGreaterEqual(x[0], 200)
                    a, b = [op(*x) for op in tools]
                    self.assertTrue(all(type(v) is int and v > 0 for v in (a, b)))
                    self.assertEqual((a, b), expected[2 * k : 2 * k + 2])
                    self.assertEqual((a, b), reference(i, x))
                    direction.append((a > b) - (a < b))
                self.assertEqual(
                    [s == 0 for s in direction], [i % 4 == 0, i % 4 == 1, False]
                )
                for k in (0, 1):
                    balances[k][direction[k] * direction[-1]] += 1
        for counter in balances:
            self.assertEqual(counter, {-1: 12, 0: 8, 1: 12})
        self.assertEqual(len(seen), 96)

    def test_rounding_and_dispatch_threshold(self):
        cases = {name: tools for name, _, tools, *_ in pairs()}
        for offset in (-1, 0, 1):
            a = 345 + offset
            self.assertEqual(
                cases["wind_dispatch_kw"][0](a, 345, 36, 10),
                a - (36 if offset >= 0 else 0),
            )
            self.assertEqual(
                cases["focus_plane_count"][1](a, 16, 15, 11), 31 + int(offset > 0)
            )
            self.assertEqual(
                cases["sounding_intervals"][0](a, 15, 31, 12), 24 - int(offset < 0)
            )
