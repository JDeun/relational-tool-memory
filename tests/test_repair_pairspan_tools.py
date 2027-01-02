"""R7312. Check the blind operation bank without loading model results."""

import math
import unittest
from datetime import datetime

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_grounded_tools as grounded
import rtm_repair_latepair_tools as late
import rtm_repair_pairspan_tools as tools
import rtm_repair_querybank_tools as query
import rtm_repair_queryfit_tools as queryfit
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as repeat
import rtm_repair_reweigh_tools as reweigh
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as value
from test_repair_followon_inputs import fields, key


class PairSpanTools(unittest.TestCase):
    def test_bank_and_literals(self):
        bank = tools.bank()
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(bank, tools.bank()))
        self.assertEqual(np.shape(tools.NAMES), (8, 2))
        self.assertEqual(len(set(np.ravel(tools.NAMES))), 16)
        literals = list(fields(bank, tools.execute))
        self.assertEqual(len(set(map(key, literals))), 480)
        for text in literals:
            with self.subTest(text=text):
                self.assertTrue(1 <= len(text) <= 60)
                self.assertTrue(text.isprintable())
                self.assertNotIn(chr(96), text)
                self.assertNotIn(" -> ", text)
                self.assertEqual(text.strip(), text)

    def test_disjoint_from_thirteen_previous_banks(self):
        current = set(map(key, fields(tools.bank(), tools.execute)))
        for panel, execute in (
            (tag, tag.execute),
            (reliant, tag.execute),
            (far, far.execute),
            (fresh, far.execute),
            (follow, far.execute),
            (blind, blind.execute),
            (query, query.execute),
            (late, late.execute),
            (repeat, repeat.execute),
            (value, value.execute),
            (reweigh, reweigh.execute),
            (queryfit, queryfit.execute),
            (grounded, grounded.execute),
        ):
            with self.subTest(panel=panel.__name__):
                self.assertFalse(
                    current.intersection(map(key, fields(panel.bank(), execute)))
                )

    def test_matched_format_and_direction(self):
        for g, row in enumerate(tools.bank()):
            pairs = [tuple(tools.execute(g, side, x) for side in (0, 1)) for x in row]
            for x, (a, b) in zip(row, pairs, strict=True):
                with self.subTest(group=g, text=x):
                    self.assertEqual(len(a), len(b))
                    self.assertEqual(sum(map(str.isdigit, a)), sum(map(str.isdigit, b)))
            self.assertEqual(sum(a < b for a, b in pairs[:4]), 2)
            self.assertEqual(sum(a < b for a, b in pairs[4:]), 8)
            if g == 1:
                for side in (0, 1):
                    slots = [
                        [e.split("@")[0] for e in x.split()].index(pair[side])
                        for x, pair in zip(row, pairs, strict=True)
                    ]
                    self.assertEqual(sorted(slots[:4]), list(range(4)))
                    self.assertEqual(sorted(slots[4:]), sorted(list(range(4)) * 4))

    def test_operations_on_every_input(self):
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, text=x):
                    a, b = (tools.execute(g, side, x) for side in (0, 1))
                    if g == 0:
                        total, u, v = map(int, x.split())
                        self.assertEqual(int(a) + int(b), total)
                        self.assertEqual(int(a) * v, int(b) * u)
                    elif g == 1:
                        dates = {}
                        for item in x.split():
                            event, time = item.split("@")
                            dates[event] = datetime.fromisoformat(
                                "2000-06-01T" + time + ":00"
                            )
                        chronological = sorted(dates, key=dates.get)
                        self.assertEqual((a, b), (chronological[0], chronological[-1]))
                    elif g == 2:
                        pixels = np.array([p.split() for p in x.split("|")], dtype=int)
                        for result, neighbors in ((a, pixels[:2]), (b, pixels[2:])):
                            self.assertEqual(
                                list(map(int, result.split())),
                                [math.ceil(n) for n in neighbors.mean(axis=0)],
                            )
                    elif g == 3:
                        shift, notes = x.split("|")
                        for n, up, down in zip(
                            notes.split(), a.split(), b.split(), strict=True
                        ):
                            self.assertEqual((int(up) - int(n)) % 12, int(shift) % 12)
                            self.assertEqual((int(n) - int(down)) % 12, int(shift) % 12)
                            self.assertEqual((len(up), len(down)), (2, 2))
                            self.assertTrue(0 <= int(up) < 12 and 0 <= int(down) < 12)
                    elif g == 4:
                        known = {i: n for i, n in enumerate(x.split()) if n != "?"}
                        self.assertEqual(len(x.split()), len(a.split()))
                        for i, (before, after) in enumerate(
                            zip(a.split(), b.split(), strict=True)
                        ):
                            self.assertEqual(
                                before, known[max(k for k in known if k <= i)]
                            )
                            self.assertEqual(
                                after, known[min(k for k in known if k >= i)]
                            )
                    elif g == 5:
                        count, src, dst = x.split()
                        stack = list(src)
                        lifted = [stack.pop() for _ in range(int(count))]
                        self.assertEqual(a, dst + "".join(lifted))
                        self.assertEqual(b, dst + "".join(reversed(lifted)))
                    elif g == 6:
                        w, h, t, r, d, l, border = map(int, x.split())
                        self.assertEqual(int(a) - l - r - 2 * border, w)
                        self.assertEqual(int(b) - t - d - 2 * border, h)
                    else:
                        point, values = x.split("|")
                        coeff = list(map(int, values.split()))
                        for result, terms in ((a, reversed(coeff)), (b, coeff)):
                            self.assertEqual(
                                int(result),
                                sum(c * int(point) ** j for j, c in enumerate(terms)),
                            )

    def test_unseen_inputs(self):
        for g, (x, a, b) in enumerate(
            (
                ("36 2 6", "9", "27"),
                ("X@23:30-05 Y@03:00+10 Z@11:00+00", "Y", "X"),
                ("1 2 3|2 3 4|0 100 254|6 200 255", "2 3 4", "3 150 255"),
                ("13|00 11 02", "01 00 03", "11 10 01"),
                ("08 ? ? 4 ? 17", "08 08 08 4 4 17", "08 4 4 4 17 17"),
                ("3 ABCD XY", "XYDCB", "XYBCD"),
                ("100 200 1 2 3 4 5", "116", "214"),
                ("-2|3 4 5", "9", "15"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_inputs(self):
        for g, side, x in (
            (-1, 0, "4 1 1"),
            (8, 0, "4 1 1"),
            (0, 2, "4 1 1"),
            (0, 1, ""),
            (0, 1, "1 2 3"),
            (0, 0, "3 1 -1"),
            (1, 0, "A@24:00+05 B@04:12+00"),
            (1, 0, "A@12:00+05 B@07:00+00"),
            (1, 1, "A@12:00+08 A@07:00+00"),
            (1, 1, "A@12:00 B@07:00+04"),
            (2, 0, "1 2 3|1 2 3|1 2 3|1 2 256"),
            (2, 1, "1 2 3|1 2|1 2 3|1 2 3"),
            (3, 1, "4|12 03"),
            (3, 0, "-2|05 06"),
            (4, 1, "? 4 5"),
            (4, 0, "1 X 5"),
            (4, 0, "1 2 ?"),
            (5, 0, "4 ABC D"),
            (5, 1, "0 ABC D"),
            (6, 0, "10 11 2 2 2 2 -3"),
            (7, 1, "2|"),
        ):
            with self.subTest(group=g, text=x), self.assertRaises(ValueError):
                tools.execute(g, side, x)
