import unittest

from rtm_repair_apibind_numeric import entries as earlier_calls
from rtm_repair_apimemo_numeric import entries

# Inputs and hand-computed expected values for past, probe and request.
EXPECTED = (
    ((([7, 3, 9],), 3, 9), (([1, 5, -2],), -2, 5), (([6, 10, 4],), 4, 10)),
    (((6, 8), 24, 2), ((9, 15), 45, 3), ((10, 25), 50, 5)),
    ((([1, 3, 11],), 5, 3), (([4, 10, 10],), 8, 10), (([2, 2, 17],), 7, 2)),
    (
        (([1, 1, 4, 6, 9],), 1, 4),
        (([2, 5, 6, 8, 8],), 8, 6),
        (([0, 0, 3, 5, 7],), 0, 3),
    ),
    (((8, 3), 11, 5), ((2, -4), -2, 6), ((9, -5), 4, 14)),
    (((2, 3), 6, 8), ((-3, 3), -9, -27), ((5, 2), 10, 25)),
    (((23, 5), 3, 4), ((17, 8), 1, 2), ((62, 9), 8, 6)),
    (((5, 6), 3, 4), ((8, 9), 1, 8), ((10, 7), 13, 2)),
    (((3, 1), 6, 1), ((-8, 2), -32, -2), ((15, 2), 60, 3)),
    (
        (([2, 4, 6], 2), 0, 1),
        (([1, 2, 5, 7], 5), 2, 3),
        (([1, 2, 3, 4, 7], 7), 4, 5),
    ),
    (
        ((2, [7, 4, 8]), [8, 7], [4, 7]),
        ((2, [3, 6, 5]), [6, 5], [3, 5]),
        ((2, [2, 1, 9]), [9, 2], [1, 2]),
    ),
    (
        (([8, 2, 7],), (8, 2), (2, 7)),
        (([1, 3, 9],), (1, 3), (3, 9)),
        (([6, 5, 4],), (6, 5), (5, 4)),
    ),
    ((([8, 5, 4],), 8, 4), (([2, 0, 7],), 2, 7), (([5, 3, 1],), 5, 1)),
    ((([2, 3, 4],), 9, 24), (([3, -2, 4],), 5, -24), (([1, 2, 5],), 8, 10)),
    ((([1, 5, 1], 1), 2, 5), (([4, 7, 9], 2), 0, 9), (([8, 7, 0], 0), 1, 8)),
    (((-1.25,), -1, -2), ((3.5,), 4, 3), ((6.25,), 7, 6)),
)


class ApiMemoNumeric(unittest.TestCase):
    def test_hand_computed_rows(self):
        for pair, expected in zip(entries(), EXPECTED, strict=True):
            with self.subTest(operations=pair[:2]):
                for row, (args, left, right) in zip(pair[2:], expected, strict=True):
                    self.assertIs(type(left), type(right))
                    self.assertEqual(row, (repr(args), repr(left), repr(right)))

    def test_layout_and_distinct_values(self):
        panel = entries()
        self.assertIsInstance(panel, tuple)
        self.assertEqual(len(panel), 16)
        self.assertEqual(panel, entries())
        self.assertEqual(len({name for pair in panel for name in pair[:2]}), 32)
        self.assertEqual(len({r[0] for pair in panel for r in pair[2:]}), 48)
        for pair in panel:
            with self.subTest(operations=pair[:2]):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({v for r in pair[2:] for v in r[1:]}), 6)
                for args, left, right in pair[2:]:
                    for text, limit in ((args, 28), (left, 16), (right, 16)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), limit)

    def test_no_inputs_reused_from_apibind(self):
        # Strip the tuple wrapper and singleton comma to match the earlier calls.
        old = {call.partition("(")[2][:-1] for p in earlier_calls() for call in p[:2]}
        current = {r[0][1:-1].removesuffix(",") for p in entries() for r in p[2:]}
        self.assertEqual(current & old, set())

    def test_both_rank_reversals_on_new_requests(self):
        orders = {(past[1] > past[2], req[1] > req[2]) for past, _, req in EXPECTED}
        self.assertEqual(
            orders, {(False, False), (False, True), (True, False), (True, True)}
        )
