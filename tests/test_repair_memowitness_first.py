"""Check the workshop panel against pinned inputs and its declared rules."""

import unittest
from ast import literal_eval
from collections import Counter

from rtm_repair_memowitness_first import FIELDS, pairs
from test_repair_memofield_results import get


class WorkshopRules(unittest.TestCase):
    def test_expected_answers(self):
        rows = pairs()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len(FIELDS), 8)
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len({r[0] for r in rows}), 32)
        self.assertEqual(len({x for r in rows for x in r[3:6]}), 96)
        for name, purposes, functions, old, recent, question, expected in rows:
            with self.subTest(name=name):
                self.assertEqual(len(set(purposes)), 2)
                self.assertEqual(len(functions), 2)
                values = []
                for args in (old, recent, question):
                    self.assertIn(len(args), (3, 4, 5))
                    self.assertEqual(len(args), len(old))
                    self.assertLess(args[0], 200)
                    values.extend(f(*args) for f in functions)
                self.assertEqual(tuple(values), expected)
                for n in (*old, *recent, *question, *values):
                    self.assertIs(type(n), int)
                    self.assertGreater(n, 0)

    def test_independent_inputs(self):
        inputs = {x for row in pairs() for x in row[3:6]}
        names = {row[0] for row in pairs()}
        for n in (7804, 7822, 7840, 7858, 7882, 7900, 7930, 7966, 7981):
            with self.subTest(panel=n):
                d = get(n)
                self.assertTrue(
                    inputs.isdisjoint(
                        literal_eval(str(x)) for x in d["runs"][..., 0].flat
                    )
                )
                if "names" in d:
                    self.assertTrue(
                        names.isdisjoint(str(x).lower() for x in d["names"].flat)
                    )
                if "groups" in d:
                    self.assertTrue(
                        set(FIELDS).isdisjoint(str(x).lower() for x in d["groups"].flat)
                    )

    def test_signs_by_collision_position(self):
        # Within each collision pattern, every admissible triple of signs
        # appears equally often, including both possible target directions.
        counts = [Counter() for _ in range(4)]
        for index, row in enumerate(pairs()):
            values = row[-1]
            signs = tuple(
                (a > b) - (a < b)
                for a, b in zip(values[::2], values[1::2], strict=True)
            )
            self.assertEqual(
                [s == 0 for s in signs], [index % 4 == 0, index % 4 == 1, False]
            )
            counts[index % 4][signs] += 1
        for k, c in enumerate(counts):
            self.assertEqual(len(c), 4 if k < 2 else 8)
            self.assertEqual(set(c.values()), {2} if k < 2 else {1})
        for probe in (0, 1):
            relative = Counter(t[probe] * t[2] for c in counts for t in c.elements())
            self.assertEqual(relative, {-1: 12, 0: 8, 1: 12})

    def test_workshop_boundaries(self):
        functions = {row[0]: row[2] for row in pairs()}
        coil, compress = functions["spring_compressed_height"]
        self.assertEqual([coil(t, 16, 3, 92, 19) for t in (47, 48, 49)], [48, 48, 49])
        self.assertEqual(compress(48, 16, 3, 92, 19), 73)
        _, bill = functions["organ_stop_price"]
        self.assertEqual([bill(n, 30, 25, 120) for n in (7, 8, 9)], [240, 240, 360])
        _, sacks = functions["mill_sack_remainder"]
        self.assertEqual([sacks(n, 20, 3, 10) for n in (92, 93, 94)], [12, 3, 4])
        narrow, wide = functions["pencil_slats_needed"]
        self.assertEqual(narrow(72, 8, 8, 10), 18)
        self.assertEqual(wide(72, 8, 8, 10), 16)
        self.assertEqual(wide(73, 8, 8, 10), 18)
