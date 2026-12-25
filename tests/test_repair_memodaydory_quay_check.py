"""No private QUAY records. Contradictions in made-up public totals."""

import unittest

import rtm_repair_memodaydory_quay_check as check


class Counts(unittest.TestCase):
    def test_conservation(self):
        row = {
            "total": 5,
            "correct": 2,
            "deferred": 2,
            "nondeferred": 3,
            "nondeferredErrors": 1,
            "fixedByInternal": 2,
            "lostByInternal": 1,
        }
        ref = {"total": 5, "correct": 3}
        check.comparison(row, ref)
        for k in (
            "total",
            "correct",
            "nondeferred",
            "deferred",
            "fixedByInternal",
            "lostByInternal",
        ):
            with self.assertRaises(ValueError):
                check.comparison({**row, k: row[k] + 1}, ref)

    def test_invalid_errors(self):
        row = {
            "total": 1,
            "correct": 1,
            "deferred": 1,
            "nondeferred": 0,
            "nondeferredErrors": 1,
            "fixedByInternal": 0,
            "lostByInternal": 0,
        }
        with self.assertRaises(ValueError):
            check.comparison(row, row)
