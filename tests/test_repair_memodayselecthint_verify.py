"""Synthetic upper bounds for R8963, including exhaustive small-budget tests."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayselecthint_score as score
import rtm_repair_memodayselecthint_verify as audit

eq = np.testing.assert_array_equal


class SelectionAuditTest(unittest.TestCase):
    def setUp(self):
        target = np.indices((64, 4)).sum(axis=0) % 2
        self.truth = {"target": target}
        correct = np.zeros((2, 7, 64, 4), dtype=np.int64)
        # In each pair, arm 3 wins the first policy and arm 4 the second.
        # The second policy has an additional hit available from each other arm.
        correct[:, 3, ::2] = 1
        correct[:, 3, 1::2, 0] = 1
        correct[:, 4, 1::2, 1:3] = 1
        correct[:, 6, 1::2] = 1
        correct[:, 0, ::2] = 1
        correct[0, 0, 1::2, 0] = 1
        correct[1, 0, 1::2, :2] = 1
        self.lock = {"pred": (1 - correct) ^ target}
        wall = np.full((7, 64, 4), 12.0)
        wall[3, 1::2] = 7
        wall[4, ::2] = 7
        self.raw = [{"wallMs": wall.copy()} for _ in range(2)]
        self.raw[0]["wallMs"][6] = 5
        self.raw[1]["wallMs"][6] = 4

    def check(self):
        scored = score.summarize(self.raw, self.lock, self.truth)
        return audit.verify(self.raw, self.lock, self.truth, scored)

    def test_granularity_and_strict_speed_boundary(self):
        result = self.check()
        eq(result["ceiling"], [[[160, 192, 224], [160, 256, 256]]] * 2)
        eq(result["targetHits"], [166, 198])
        eq(result["minPolicies"], [26, -1])
        eq(result["bothWrong"], [32, 32])
        eq(result["fastestMs"], [1792, 1792])
        eq(result["maxGoodput"], [125, 125])
        eq(result["earlyGoodput"], [100, 125])
        eq(result["feasible"], [True, False])
        self.raw[1]["wallMs"][6, 0, 0] += 0.001
        eq(self.check()["feasible"], [True, True])

    def test_no_edit_needed_and_unreachable_target(self):
        self.lock["pred"][:, 4] = self.truth["target"]
        self.lock["pred"][1, 2] = self.truth["target"]
        result = self.check()
        eq(result["minPolicies"], [0, -1])
        eq(result["targetHits"], [166, 262])
        eq(result["feasible"], [True, False])

    def test_exact_activation_budgets_allow_losses_and_ties(self):
        rng = np.random.default_rng(352)
        for n in range(1, 9):
            errors = rng.integers(2, size=(7, n, 4)).astype(bool)
            expected = [-1] * (n + 1)
            for bits in product((0, 1), repeat=n):
                k = sum(bits)
                hits = sum(
                    np.count_nonzero(~errors[4 - bit, i]) for i, bit in enumerate(bits)
                )
                expected[k] = max(expected[k], hits)
            eq(audit._budgets(errors), expected)

    def test_reject_corrupt_scores_and_invalid_inputs(self):
        scored = self.check()
        for key, value in scored.items():
            with self.subTest(key=key):
                bad = ~value if key == "feasible" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.verify(self.raw, self.lock, self.truth, scored | {key: bad})
        for wall in (np.nan, 0.0, -1.0):
            self.raw[0]["wallMs"][3, 0, 0] = wall
            with self.assertRaises(ValueError):
                audit.verify(self.raw, self.lock, self.truth, scored)
        self.raw[0]["wallMs"][3, 0, 0] = 12
        self.lock["pred"][1, 4, 0, 0] = 2
        with self.assertRaises(ValueError):
            audit.verify(self.raw, self.lock, self.truth, scored)

    def test_synthetic_report(self):
        sources = {8957: self.raw[0], 8958: self.raw[1], 8959: self.lock}
        pins = {n: str(n) for n in (8948, 8955, 8957, 8958, 8959, 8962)}
        scored = score.summarize(self.raw, self.lock, self.truth)
        with (
            patch.object(audit.prior, "read", side_effect=sources.__getitem__),
            patch.object(audit.prior, "labels", return_value=self.truth),
            patch.object(audit.data, "read", side_effect={8962: scored}.__getitem__),
            patch.object(audit.data, "PINS", pins),
        ):
            metadata, arrays = audit.report()
        self.assertEqual(metadata["run"], 8963)
        self.assertEqual(metadata["sources"], list(pins.values()))
        eq(arrays["reproduced"], [True, True])
        eq(arrays["feasible"], [True, False])
