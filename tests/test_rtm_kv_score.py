import unittest

import numpy as np
import rtm_kv_score as s


class Accounting(unittest.TestCase):
    def test_budget_and_tamper(self):
        picks = [[2, 3, 4, 5], [2, 3], [2]]
        r = {
            "edit": 1,
            "start": 1,
            "n": 13,
            "old_n": 13,
            "route": {name: picks for name in s.SPARSE},
            "outside_error": [0.0, 0.0, 0.0],
        }
        expected = 12 + 8 * 6 + 6 * 9 + 5 * 12
        self.assertEqual(s.schedule(r), expected)
        r["route"]["delta"] = [[2, 4, 5, 6], [2, 3], [2]]
        with self.assertRaises(AssertionError):
            s.schedule(r)
        r["route"]["delta"] = [[2, 3, 5, 6], [3, 6], [6]]
        self.assertEqual(s.route_comparison(r, "delta"), 6 + 9 + 12)

    def test_order_and_diff(self):
        c = {"order": [1, 0], "target": [0, 1]}
        a = s.truth(c, [0, 0], [0, 0])
        b = s.truth(c, [1, 1], [0, 0])
        self.assertEqual(a.tolist(), [0, 1, 0, 1])
        self.assertEqual(b.tolist(), [1, 0, 0, 0])
        wins = s.diff(np.stack([a, b, b]), np.stack([b, a, a]))
        self.assertEqual(
            wins["related"], {"gain": 2, "loss": 1, "gap": 1, "leave_one_min": 0}
        )
        self.assertEqual(wins["other"]["leave_one_min"], -2)

    def test_sibling(self):
        row = {
            "predictions": {k: [1, 0] for k in s.NAMES},
            "margins": {k: [0.5, 0.4, -0.1] for k in s.NAMES},
        }
        s.check_answers(row)
        row["predictions"]["linked"] = [1, 1]
        with self.assertRaises(AssertionError):
            s.check_answers(row)
