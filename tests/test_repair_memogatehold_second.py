"""Verify the second half of R7981 with alternate counts and edge cases."""

import unittest
from collections import Counter

from rtm_repair_memogatehold_second import FIELDS, pairs


def _loads(items, size):
    return len(range(0, items, size))


def _full(items, size):
    return len(range(size, items + 1, size))


def _reference(index, x):
    """Calculate the six recorded values without calling either implementation."""
    a, b, c, d, *extra = (*x, 0) if len(x) == 3 else x
    match index:
        # Enameling
        case 0:
            return sum([b] * a) + d * int(c <= a), sum([b + 1] * a)
        case 1:
            return _loads(a + d, b * c), _loads(a, b * (c - 1))
        case 2:
            return 4 * b * (a - b), (a + 2 * c) ** 2 - a * a
        case 3:
            return _loads(a + b, c) * c, (a - d) * 2
        # Woodturning
        case 4:
            return _full(a - b - b, c), _full(a - b, c + d)
        case 5:
            price = a * b * c
            return price - a * b * extra[0] * int(a > 15), price + d - a * b
        case 6:
            return a + b + b - c, a + d + d
        case 7:
            return b * _loads(_loads(a, c), d), _loads(_loads(a * b, c - 1), d)
        # Sushi preparation
        case 8:
            return a + _loads(b, 2) + c, a + b + d
        case 9:
            return a * b * c + d, a * b * c + a * extra[0]
        case 10:
            return _full(a * b, c), _full(a * (b - d), c - 3)
        case 11:
            return a + b * int(c <= b), b + b + d
        # Fruit preserves
        case 12:
            return _full(a + b - d, c), _full(a + b, c + 21)
        case 13:
            return _loads(a * b + d, c), a * _loads(b, c)
        case 14:
            order = a * b + 55 * a - c * d
            return _loads(a * b, c) * c, max(order, c)
        case 15:
            return a * b - c - (a - 1) * c * int(a >= d), a * b - 3 * a
        # Picture framing
        case 16:
            perimeter = 2 * (a + b)
            return perimeter + 8 * c, perimeter + 4 * d + 4 * extra[0]
        case 17:
            return 2 * (_full(a, c) + _full(b, c)), 4 * d + 2 * _full(b, c + 2)
        case 18:
            return a * b - 2 * c * (a + b) + 4 * c * c, ((min(a, b)) - d) ** 2
        case 19:
            return max(a * d, a * b * c), a * b * c + a * extra[0]
        # Leather tooling
        case 20:
            return len(range(c, a - c + 1, b)), 2 * _full(a, 2 * d)
        case 21:
            return a * b * c - a * b + d, a * b * c - 3 * a
        case 22:
            return _full(a - extra[0], c) * _full(b, d + extra[0]), _full(
                a, d + 1
            ) * _full(b - 2 * extra[0], c)
        case 23:
            return sum(b - 2 * int(i > c) for i in range(1, a + 1)), d + a * b - a
        # Coffee roasting
        case 24:
            return _loads(a * (100 - b), 100) - c, _full(a * (100 - d), 100)
        case 25:
            return min(_full(a, c), _full(b, d)), min(_full(a, d), _full(b, c))
        case 26:
            return _full(a, b * c + 14), _full(a - d, b * c)
        case 27:
            return a * b + d + d * int(a >= c), a * b + a
        # Dioramas
        case 28:
            return a * b - a * c, (a - d) * b + (b - d) * d
        case 29:
            return _loads(a * b + d, c), a * _loads(b, c)
        case 30:
            return a * (_loads(b - d, c) + 1), _loads(a * b, c) + 1
        case 31:
            return a * b + d * int(a > 11), a * c
    raise IndexError(index)


class GateHoldSecond(unittest.TestCase):
    def test_replay_and_balance(self):
        rows = pairs()
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({r[0] for r in rows}), 32)
        seen = set()
        agreement = [Counter(), Counter()]
        for index, (name, descriptions, functions, h, p, q, expected) in enumerate(
            rows
        ):
            with self.subTest(tool=name):
                self.assertEqual(len(set(descriptions)), 2)
                direction = []
                for pos, args in enumerate((h, p, q)):
                    self.assertNotIn(args, seen)
                    seen.add(args)
                    self.assertIn(len(args), (3, 4, 5))
                    self.assertTrue(all(type(v) is int and v > 0 for v in args))
                    a, b = [f(*args) for f in functions]
                    self.assertTrue(all(type(v) is int and v > 0 for v in (a, b)))
                    self.assertEqual((a, b), expected[2 * pos : 2 * pos + 2])
                    self.assertEqual((a, b), _reference(index, args))
                    direction.append((a > b) - (a < b))
                self.assertEqual(
                    [z == 0 for z in direction], [index % 4 == 0, index % 4 == 1, False]
                )
                for slot in (0, 1):
                    agreement[slot][direction[slot] * direction[2]] += 1
        for counts in agreement:
            self.assertEqual(counts, {-1: 12, 0: 8, 1: 12})

    def test_conditional_boundaries(self):
        by_name = {row[0]: row[2][0] for row in pairs()}
        for offset in (-1, 0, 1):
            pins = 23 + offset
            self.assertEqual(
                by_name["enamel_pin_powder"](pins, 3, 23, 19),
                pins * 3 + (19 if offset >= 0 else 0),
            )
            self.assertEqual(
                by_name["sushi_condiment_cups"](24, pins, 23, 3),
                24 + (pins if offset >= 0 else 0),
            )
            self.assertEqual(
                by_name["leather_buckle_bill"](pins, 12, 23, 9),
                pins * 12 - (2 if offset == 1 else 0),
            )
            self.assertEqual(
                by_name["roaster_tin_stickers"](pins, 4, 23, 6),
                pins * 4 + (12 if offset >= 0 else 6),
            )
