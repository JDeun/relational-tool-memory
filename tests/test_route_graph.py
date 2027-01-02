"""Structural checks over all 64 hypothetical road states."""

import unittest
from collections import Counter

import numpy as np
from route_graph import CASES, INTERVENTIONS, Request, reach, table


class CorridorTests(unittest.TestCase):
    def test_hypothesis_table(self):
        rows = table()
        self.assertIs(rows, table())
        self.assertEqual(rows.shape, (42, 64))
        self.assertEqual(rows.dtype, np.uint8)
        with self.assertRaises(ValueError):
            rows.setflags(write=True)
        self.assertEqual(len(set(map(bytes, rows))), len(CASES))
        self.assertTrue(np.all(rows[:, 0] == 0))
        self.assertTrue(np.all(rows[:, -1] == 1))
        for leg in range(6):
            np.testing.assert_array_equal(rows[leg], (np.arange(64) >> leg) & 1)

    def test_switch_support(self):
        counts = Counter()
        for q, row in enumerate(table()):
            support = sum(
                np.any(row != row[np.arange(64) ^ (1 << i)]) for i in range(6)
            )
            self.assertTrue(support == 1 if q < 6 else 2 <= support <= 5)
            counts[int(support)] += 1
        self.assertEqual(counts, {1: 6, 2: 13, 3: 16, 4: 5, 5: 2})

    def test_interventions_are_real_and_local(self):
        self.assertEqual(INTERVENTIONS, tuple(range(20, 42)))
        for q in INTERVENTIONS:
            start, end, bypasses = CASES[q]
            baseline = CASES.index(Request(start, end))
            self.assertTrue(all(start <= a < b <= end for a, b in bypasses))
            gain = np.flatnonzero(table()[q] > table()[baseline])
            self.assertTrue(len(gain))
            witness = int(gain[0])
            self.assertEqual(reach(witness, baseline), 0)
            self.assertEqual(reach(witness, q), 1)
            self.assertEqual(reach(witness, baseline), 0)

    def test_against_boolean_routes(self):
        # Independent gate equations for each family of requests.
        for q, (start, end, bypasses) in enumerate(CASES):
            required = set(range(start, end))
            alternatives = set()
            if len(bypasses) == 1:
                required.remove(bypasses[0][0])
            if len(bypasses) == 2:
                x = bypasses[0][0]
                required -= {x, x + 1, x + 2}
                alternatives = {x, x + 2}
            for state in range(64):
                available = {i for i in range(6) if state & (1 << i)}
                answer = required <= available and (
                    not alternatives or bool(alternatives & available)
                )
                self.assertEqual(table()[q, state], int(answer))

    def test_invalid_index(self):
        for state, q in ((-1, 0), (64, 0), (0, -1), (0, len(CASES))):
            with self.assertRaises(ValueError):
                reach(state, q)
