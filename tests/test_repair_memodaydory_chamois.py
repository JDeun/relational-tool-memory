import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_chamois as c


class Scalar:
    """Wrap the hand example so each operation is counted independently."""

    def __init__(self, x, tally):
        self.x = Q(x)
        self.tally = tally

    def __mul__(self, y):
        self.tally["mul"] += 1
        return Scalar(self.x * y.x, self.tally)

    def __add__(self, y):
        self.tally["add"] += 1
        return Scalar(self.x + y.x, self.tally)

    def __sub__(self, y):
        self.tally["add"] += 1
        return Scalar(self.x - y.x, self.tally)


class Counts(unittest.TestCase):
    def test_hand_single_value(self):
        # One head, two key coordinates, one column and two noncommuting updates.
        routes = c.costs(1, c.Shape(2, 1, 1, 2, 1))
        tally = {"mul": 0, "add": 0}

        def num(x):
            return Scalar(x, tally)

        def dot(k, x):
            return k[0] * x[0] + k[1] * x[1]

        start = [num(2), num(4)]
        decay = num(Q(1, 2))
        pairs = [
            ([num(1), num(0)], num(Q(1, 2))),
            ([num(Q(3, 5)), num(Q(4, 5))], num(Q(1, 4))),
        ]
        query = [num(0), num(1)]
        baseline = num(3)
        x = [v * decay for v in start]
        for key, beta in pairs:
            scale = beta * dot(key, x)
            x = [v - k * scale for v, k in zip(x, key, strict=True)]
        result = baseline + dot(query, x)
        # (1,2) -> (1/2,2) -> (43/200,81/50).
        self.assertEqual(result.x, Q(231, 50))
        self.assertEqual(tally, routes["raw"]["forward"]["online"])
        tally.update(mul=0, add=0)
        w = query
        for key, beta in reversed(pairs):
            scale = beta * dot(key, w)
            w = [v - k * scale for v, k in zip(w, key, strict=True)]
        w = [v * decay for v in w]
        self.assertEqual(tally, routes["raw"]["prepared_direction"]["prepare"])
        self.assertEqual((baseline + dot(w, start)).x, result.x)
        self.assertEqual(tally, routes["raw"]["reverse"]["online"])

    def test_grouping(self):
        row = c.costs(2, c.Shape(2, 3, 4, 1, 2))
        trace = row["trace"]
        self.assertEqual(trace["total"], 24)
        self.assertEqual(trace["total_expanded"], 32)
        self.assertEqual(row["raw"]["forward"]["elements"]["retained"], 28)
        self.assertEqual(row["raw"]["prepared_direction"]["elements"]["retained"], 8)
        self.assertEqual(row["matrix"]["prepared_basis"]["elements"]["retained"], 16)
        self.assertEqual(
            row["matrix"]["prepared_basis"]["online"], {"mul": 48, "add": 48}
        )

    def test_single_coordinate(self):
        row = c.costs(2, c.Shape(1, 1, 1, 1, 1))
        self.assertEqual(row["matrix"]["forward"]["online"], {"mul": 8, "add": 3})
        self.assertEqual(row["raw"]["reverse"]["once"], {"mul": 9, "add": 3})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            c.costs(0)
        with self.assertRaises(ValueError):
            c.costs(1, c.Shape(2, 2, 3, 1, 2))
