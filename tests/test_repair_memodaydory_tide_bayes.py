"""Tiny four-variable worlds. Independent subset enumeration for Tide."""

import unittest
from fractions import Fraction
from itertools import combinations

import rtm_repair_memodaydory_tide_bayes as tide


def check(u, d, b=0):
    return [[u, 0, b], [u, 1, b ^ d]]


def toy(old=(0, 1), p=0):
    return {
        "n": 4,
        "x": 3,
        "anchor": [3, 0, 1],
        "old": [check(0, p)] + [check(2**i, p ^ int(i in old), 1) for i in range(4)],
        "initial": check(2, 1),
        "options": [0, 1, 4],
    }


def reference(old, p):
    # Choose the mode first. Keep overlapping hypotheses as separate rows.
    masks = list(combinations(range(4), 1)) + list(combinations(range(4), 2))
    modes = [
        [(old, p)],
        [(old, 1 - p)],
        [(m, q) for m in masks for q in (0, 1)],
        [(m, p) for m in masks if len(m) == len(old) and set(m).isdisjoint(old)],
    ]
    rows = []
    for mode in modes:
        for m, q in mode:
            if (q + int(1 in m)) % 2 != 1:
                continue
            y = (1 + q + int(0 in m) + int(1 in m)) % 2
            effects = (q, (q + int(0 in m)) % 2, (q + int(2 in m)) % 2)
            rows.append((y, effects, Fraction(1, len(mode))))
    return rows


class TestTide(unittest.TestCase):
    def test_both_mask_sizes_and_polarities(self):
        for old, p in (((0,), 0), ((0, 1), 0), ((1, 2), 1), ((2,), 1)):
            row = toy(old, p)
            rows = reference(old, p)
            total = sum(w for _, _, w in rows)
            result = tide.profile(row)
            prior = sum(w * y for y, _, w in rows) / total
            old_y = (1 + p + int(0 in old) + int(1 in old)) % 2
            self.assertEqual(result["prior"], float(prior))
            self.assertEqual(result["trust"], float(prior if old_y else 1 - prior))
            risks = []
            for k, u in enumerate(row["options"]):
                risk = Fraction(0)
                for d in (0, 1):
                    matched = [(y, w) for y, e, w in rows if e[k] == d]
                    prob = sum(y * w for y, w in matched) / sum(w for _, w in matched)
                    for b in (0, 1):
                        self.assertEqual(tide.predict(row, check(u, d, b)), float(prob))
                    risk += sum(w * (y - prob) ** 2 for y, w in matched) / total
                risks.append(risk)
            self.assertEqual(result["risk"], list(map(float, risks)))
            self.assertEqual(result["arm"], risks.index(min(risks)))

    def test_flat_tie_and_singleton_target(self):
        row = toy((0,))
        row.update(x=1, anchor=[1, 0, 0], initial=check(2, 0), options=[3, 0, 5])
        result = tide.profile(row, flat=True)
        self.assertEqual(result["arm"], 0)
        self.assertEqual(result["risk"][:2], [0.225, 0.225])
        self.assertEqual(result["prior"], 0.6)
        self.assertEqual(tide.predict(row, check(0, 0), flat=True), 0.5)

    def test_bad_pair_and_illegal_observation(self):
        for bad in (
            None,
            [],
            [[0, 0, 0]],
            [[0, 0, 1], [0, 0, 0]],
            [[0, 0, 1], [4, 1, 0]],
            check(1, 2),
            check(3, 0),
            check(2, 0),
            check(16, 1),
            check(0, 1, True),
            [check(0, 0), check(1, 1)],
        ):
            with self.assertRaises(ValueError):
                tide.predict(toy(), bad)

    def test_bad_rows(self):
        for row in (
            toy(()),
            toy((0, 1, 2)),
            {**toy(), "mode": "keep"},
            {**toy(), "n": 3},
            {**toy(), "initial": check(0, 0)},
            {**toy(), "x": 15},
            {**toy(), "options": [0, 1, 1]},
            {**toy(), "options": [0, 1, 3]},
            {**toy(), "anchor": [3, 1, 1]},
            {**toy(), "old": toy()["old"][1:]},
        ):
            with self.assertRaises(ValueError):
                tide.profile(row)
