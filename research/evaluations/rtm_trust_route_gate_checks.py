"""Verify truncation and tie handling in verification stop decisions."""

import unittest

import rtm_trust_route_gate as gate


class Gate(unittest.TestCase):
    def test_prefix(self):
        row = {"conflict": [0, 1], "risk": [0.1, 0.24], "value": [0.0, 0.0005]}
        c = gate.first(row)
        later = {k: v + [1] * 6 for k, v in row.items()}
        self.assertEqual(c, gate.first(later))
        row["risk"] = [0.25]
        r = gate.first(row)
        self.assertFalse(r["earlyC"])
        row["conflict"] = [1]
        tie = gate.first(row)
        self.assertTrue(tie["tie"])
        end = gate.first({"conflict": [0] * 7, "risk": [0.1] * 7})
        self.assertEqual(end["index"], 7)
        fixed, sweep = gate.gates([c, r, tie, end])
        self.assertEqual(fixed["value5"], [1, 1, 1, 1])
        self.assertEqual(fixed["early"], [1, 0, 1, 1])
        self.assertEqual(fixed["late"], [0, 1, 1, 1])
        for entries in sweep.values():
            for _, _, p in entries:
                self.assertEqual(p[2:], [1, 1])
