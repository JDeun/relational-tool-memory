import unittest

from rtm_repair_apibind_numeric import entries

# Hand-computed values and public spellings, independent of the call builder.
EXPECTED = (
    ("math.gcd(18, 24)", "math.lcm(18, 24)", 6, 72),
    ("math.perm(7, 3)", "math.comb(7, 3)", 210, 35),
    ("math.floor(-2.75)", "math.trunc(-2.75)", -3, -2),
    (
        "statistics.median_high([4, 11, 14, 20])",
        "statistics.median_low([4, 11, 14, 20])",
        14,
        11,
    ),
    ("statistics.mean([7, 7, 15, 23])", "statistics.mode([7, 7, 15, 23])", 13, 7),
    # Squared deviations from the mean of four sum to 24.
    ("statistics.variance([2, 2, 8])", "statistics.pvariance([2, 2, 8])", 12, 8),
    ("operator.sub(38, 12)", "operator.add(38, 12)", 26, 50),
    ("operator.mod(509, 21)", "operator.floordiv(509, 21)", 5, 24),
    ("operator.lshift(36, 2)", "operator.rshift(36, 2)", 144, 9),
    ("operator.and_(26, 23)", "operator.or_(26, 23)", 18, 31),
    (
        "bisect.bisect_right([1, 3, 3, 9], 3)",
        "bisect.bisect_left([1, 3, 3, 9], 3)",
        3,
        1,
    ),
    (
        "heapq.nsmallest(2, [9, 2, 7, 3])",
        "heapq.nlargest(2, [9, 2, 7, 3])",
        [2, 3],
        [9, 7],
    ),
    (
        "operator.indexOf([7, 9, 5, 5, 5, 5], 5)",
        "operator.countOf([7, 9, 5, 5, 5, 5], 5)",
        2,
        4,
    ),
    ("builtins.max([16, 19, 21])", "builtins.min([16, 19, 21])", 21, 16),
    ("operator.mul(5, 4)", "operator.pow(5, 4)", 20, 625),
    ("builtins.any([1, 0, 1])", "builtins.all([1, 0, 1])", True, False),
)


class ApiBindNumeric(unittest.TestCase):
    def test_hand_computed_calls_and_answers(self):
        for actual, (a, b, x, y) in zip(entries(), EXPECTED, strict=True):
            with self.subTest(left=a, right=b):
                self.assertIs(type(x), type(y))
                self.assertNotEqual(x, y)
                self.assertEqual(actual, (a, b, repr(x), repr(y)))

    def test_repeatable_independent_pairs(self):
        rows = entries()
        self.assertIsInstance(rows, tuple)
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows, entries())
        self.assertEqual(len({call for row in rows for call in row[:2]}), 32)
        self.assertEqual(len({value for row in rows for value in row[2:]}), 32)
        self.assertEqual(len({row[0].partition("(")[2] for row in rows}), 16)

    def test_short_public_calls_with_matching_arguments(self):
        for a, b, x, y in entries():
            with self.subTest(left=a, right=b):
                self.assertEqual(a.partition("(")[2], b.partition("(")[2])
                for call in (a, b):
                    self.assertLessEqual(len(call), 45)
                    self.assertRegex(call, r"\A[a-z]+\.[a-zA-Z_]+\([0-9., \[\]-]+\)\Z")
                for value in (x, y):
                    self.assertLessEqual(len(value), 18)
                    self.assertTrue(value.isprintable())
