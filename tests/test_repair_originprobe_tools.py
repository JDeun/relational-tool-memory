"""R7324. Check generation, disjointness and independent operation semantics."""

import math
import unittest
from datetime import datetime
from hashlib import sha256
from unicodedata import lookup, name, normalize

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_grounded_tools as grounded
import rtm_repair_latepair_tools as late
import rtm_repair_originprobe_tools as tools
import rtm_repair_pairspan_tools as pairspan
import rtm_repair_querybank_tools as query
import rtm_repair_queryfit_tools as queryfit
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as repeat
import rtm_repair_reweigh_tools as reweigh
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as value
from test_repair_followon_inputs import fields, key


def _jamo(syllable, index):
    part = normalize("NFD", syllable)[index]
    return lookup("HANGUL LETTER " + name(part).split()[-1])


class OriginProbeTools(unittest.TestCase):
    def test_reproducible_bank_and_literals(self):
        bank, other = tools.bank(), tools.bank()
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(bank, other))
        np.testing.assert_array_equal(bank, other)
        self.assertEqual(
            sha256("\n".join(bank.flat).encode()).hexdigest(),
            "1ed3e746edefdc3a0ba64fa13a9649020a35455262db94f3d518b4586df9400a",
        )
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

    def test_disjoint_from_fourteen_previous_banks(self):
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
            (pairspan, pairspan.execute),
        ):
            with self.subTest(panel=panel.__name__):
                self.assertFalse(
                    current.intersection(map(key, fields(panel.bank(), execute)))
                )

    def test_matched_output_format_and_direction(self):
        for g, row in enumerate(tools.bank()):
            pairs = [tuple(tools.execute(g, side, x) for side in (0, 1)) for x in row]
            for x, (a, b) in zip(row, pairs, strict=True):
                with self.subTest(group=g, text=x):
                    self.assertEqual(len(a), len(b))
                    self.assertEqual(
                        list(map(str.isdigit, a)), list(map(str.isdigit, b))
                    )
            for subset in (pairs[:2], pairs[2:4], pairs[4:]):
                self.assertEqual(sum(a < b for a, b in subset), len(subset) // 2)

    def test_independent_operations(self):
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, text=x):
                    a, b = (tools.execute(g, side, x) for side in (0, 1))
                    if g == 0:
                        delta = np.diff([int(v) for v in x])
                        for got, change in ((a, 1), (b, -1)):
                            edges = np.flatnonzero(delta == change) + 2
                            self.assertEqual(got, " ".join(f"{i:02d}" for i in edges))
                    elif g == 1:
                        grams, w, h, d, rate = map(int, x.split())
                        for got, mass in ((a, grams), (b, w * h * d / 5)):
                            self.assertEqual(
                                got, f"{math.ceil(mass / 100) * rate} cents"
                            )
                    elif g == 2:
                        points = np.array(
                            [item.split(",") for item in x.split()], dtype=int
                        )
                        box = points.min(0) + np.ptp(points, axis=0) / 2
                        for got, center in ((a, points.mean(0)), (b, box)):
                            self.assertEqual(
                                got, ",".join(str(math.floor(v + 0.5)) for v in center)
                            )
                    elif g == 3:
                        start, stop, again, end = [
                            datetime.fromisoformat("2024-01-01T" + t + "+00:00")
                            for t in x.split()
                        ]
                        for got, elapsed in (
                            (a, (stop - start) + (end - again)),
                            (b, again - stop),
                        ):
                            self.assertEqual(got, f"{elapsed.seconds // 60} min")
                    elif g == 4:
                        table = np.array(
                            [item.split() for item in x.split("|")], dtype=int
                        )
                        np.testing.assert_array_equal(
                            list(map(int, a.split())), table.sum(1)
                        )
                        np.testing.assert_array_equal(
                            list(map(int, b.split())), table.sum(0)
                        )
                    elif g == 5:
                        n, lots = x.split("|")
                        prices = []
                        for lot in lots.split():
                            count, cost = map(int, lot.split("@"))
                            prices.extend([cost] * count)
                        self.assertEqual(a, f"{sum(prices[: int(n)])} cents")
                        self.assertEqual(b, f"{sum(prices[-int(n) :])} cents")
                    elif g == 6:
                        for got, j in ((a, 0), (b, 2)):
                            self.assertEqual(
                                got, "".join(_jamo(s, j) for s in x.replace(" ", ""))
                            )
                    else:
                        ballots = [ticket.split() for ticket in x.split("|")]
                        for got, j in ((a, 0), (b, -1)):
                            ratings = [ticket[j] for ticket in ballots]
                            for city in ballots[0]:
                                if city != got:
                                    self.assertGreater(
                                        ratings.count(got), ratings.count(city)
                                    )

    def test_unseen(self):
        for g, (text, first, second) in enumerate(
            (
                ("00110011001", "03 07 11", "05 09"),
                ("230 5 10 10 7", "21 cents", "7 cents"),
                ("0,0 7,0 0,5", "2,2", "4,3"),
                ("05:45 06:16 07:33 10:03", "181 min", "77 min"),
                ("1 2 3|4 5 6", "6 15", "5 7 9"),
                ("4|2@11 3@15 2@20", "52 cents", "70 cents"),
                ("한글 값", "ㅎㄱㄱ", "ㄴㄹㅄ"),
                ("서 동 남|서 남 동|남 서 동", "서", "동"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, text), first)
                self.assertEqual(tools.execute(g, 1, text), second)

    def test_invalid(self):
        for g, side, x in (
            (-1, 0, "010"),
            (8, 1, "101"),
            (0, 2, "0010"),
            (0, 0, "000"),
            (0, 1, "0102"),
            (0, 1, "01" * 50),
            (1, 1, "50 4 4 4 -3"),
            (2, 0, "1,2 3,4"),
            (2, 1, "1,2 3,4 5,6"),
            (3, 0, "07:00 08:00 09:00 24:00"),
            (3, 1, "07:00 09:00 08:00 10:00"),
            (4, 0, "1 2|3"),
            (5, 1, "12|3@4 5@8"),
            (5, 0, "3|5@-5"),
            (6, 0, "한가"),
            (6, 1, "a"),
            (7, 0, "동 서|서 동"),
            (7, 1, "동 서|서 남"),
            (7, 1, "동 동|동 서"),
        ):
            with self.subTest(group=g, text=x), self.assertRaises(ValueError):
                tools.execute(g, side, x)
