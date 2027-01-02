"""Toy response partitions only. No dependency on the tokenizer or its records."""

import unittest

import rtm_revive_bound as bounds


def dummy(key):
    mask = {"left": 3, "right": 12, "probe": 15, "a": 1, "b": 2, "c": 4, "d": 8}[key]
    return tuple((str(i & mask),) for i in range(16))


def scores(a, b, both):
    return {"first": a, "second": b, "both": both}


class BoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = bounds.report(dummy, (*"abcd", "probe"), "probe", "left", "right")

    def test_single_diagnostic_and_complete_probe(self):
        single = self.data["single"]
        self.assertEqual(single["unique"], scores(4, 4, 16))
        self.assertEqual(single["none"], scores(4, 4, 1))
        rows = single["diagnostics"]
        self.assertEqual([x["classes"] for x in rows], [2, 2, 2, 2, 16])
        self.assertEqual(rows[0]["max"], scores(8, 4, 2))
        self.assertEqual(rows[2]["max"], scores(4, 8, 2))
        self.assertEqual(rows[-1]["max"], scores(16, 16, 16))
        self.assertEqual([x["identifiable"] for x in rows], [False] * 4 + [True])

    def test_independent_targets_and_auxiliaries(self):
        case = self.data["four"]["independent"]
        n = 16**4
        self.assertEqual(case["denominator"], n)
        self.assertEqual(case["none"], scores(n // 4, n // 4, n // 16))
        self.assertEqual(case["probe"][0]["max"], scores(n, n // 4, n // 4))
        self.assertEqual(case["probe"][1]["max"], scores(n // 4, n, n // 4))
        for row in case["probe"][2:]:
            self.assertEqual(row["max"], case["none"])

    def test_whole_and_partial_recurrence(self):
        whole = self.data["four"]["whole"]
        self.assertEqual(whole["denominator"], 2)
        self.assertEqual(whole["none"], scores(1, 1, 1))
        for row in whole["probe"]:
            self.assertEqual(row["max"], scores(2, 2, 2))
        masks = self.data["four"]["bitwise"]
        self.assertEqual(masks["denominator"], 16)
        self.assertEqual(masks["none"], scores(4, 4, 1))
        self.assertEqual(
            [r["max"] for r in masks["probe"]],
            [scores(16, 4, 4), scores(4, 16, 4), scores(16, 16, 16), scores(16, 8, 8)],
        )

    def test_observation_aliasing_and_token_boundaries(self):
        # Joined text would incorrectly merge two different token tuples.
        a = (("ab", "c"), ("a", "bc")) * 8
        b = (("x",), ("y",)) * 8
        data = bounds._single(a, b, [((),) * 16] * 5)
        self.assertEqual(data["unique"], scores(2, 2, 2))
        self.assertEqual(data["diagnostics"][-1]["max"], scores(8, 8, 8))
        self.assertFalse(data["diagnostics"][-1]["identifiable"])

    def test_reject_invalid_table(self):
        with self.assertRaises(ValueError):
            bounds.report(lambda _: ("x",) * 16, (*"abcd", "p"), "p", "l", "r")
