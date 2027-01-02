"""Exercise the auditor independently of the sealed evaluation."""

import unittest

from sgd_control import controls
from verify_sgd import METHODS, assess, explicit_control, options, restricted_upper


class AuditTest(unittest.TestCase):
    def test_controls(self):
        for d, y in controls():
            rows = list(options(d, y))
            self.assertEqual(len(rows), 10)
            self.assertEqual(
                explicit_control(d), [next(iter(v), "") for s in y for v in s]
            )
            ids = [
                next(
                    i for i, (v, _) in enumerate(r.options) if v in (r.expected or {""})
                )
                for r in rows
            ]
            picks = {k: ids for k in METHODS}
            # Skip the recency constraint in the oracle by leaving that arm empty.
            picks["latest"] = [0] * 10
            counts, stats, *_ = assess(rows, picks, set())
            self.assertEqual(counts["turns"], 5)
            self.assertEqual(stats["inside"]["turns"], 5)
            self.assertEqual(stats["latest"]["removed"], 1)
            self.assertEqual(restricted_upper(rows, [0.0] * 36)["turns"], 5)
            self.assertEqual(counts["removed"], 1)
            self.assertEqual(counts["grounded"], 0)

    def test_same_word_wrong_evidence(self):
        d, y = controls()[0]
        row = next(options(d, y))
        idx = next(i for i, (s, _) in enumerate(row.options) if s in row.expected)
        row.locations = {(0, 500, 501)}
        _, stats, *_ = assess([row], {k: [idx] for k in METHODS}, set())
        self.assertEqual(stats["inside"]["active"], 1)
        self.assertEqual(stats["inside"]["position"], 0)
        row.locations = {row.options[idx][1]}
        _, stats, *_ = assess([row], {k: [idx] for k in METHODS}, set())
        self.assertEqual(stats["inside"]["position"], 1)
