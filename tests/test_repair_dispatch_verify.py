"""Synthetic request and exact history checks for R6903."""

import unittest
from math import comb
from unittest.mock import patch

import numpy as np
import rtm_repair_dispatch_en as en
import rtm_repair_dispatch_ko as ko
import rtm_repair_dispatch_verify as audit


class DispatchVerify(unittest.TestCase):
    def setUp(self):
        self.side = np.tile([0, 1], 24)
        self.choice = np.zeros((2, 9, 48, 4), dtype=np.int8)
        self.choice[0, 0] = [-1, -1, 1, 1]
        self.choice[1, 0] = [-1, 1, -1, 1]
        self.flip = np.zeros((17, 21))

    def test_strong_side_symmetry_and_half_credit(self):
        rate = audit.expected(self.flip, self.choice, self.side)
        np.testing.assert_allclose(rate[:, 6], 0.65)
        np.testing.assert_allclose(rate[:, 8, :, [0, 1, 3]], 0.7125)
        np.testing.assert_allclose(rate[:, 8, :, 2], 0.5875)
        np.testing.assert_allclose(rate[:, 1:6], 0.5)
        for model in range(2):
            np.testing.assert_allclose(rate[model, 0, :, 0, model::2], 0.7125)
            np.testing.assert_allclose(rate[model, 0, :, 0, 1 - model :: 2], 0.5)
        np.testing.assert_array_equal(rate[:, :, :, 0], rate[:, :, :, 3])

    def test_asymmetric_rule_distinguishes_couplings_and_corruption_order(self):
        # When both counts are majorities, a conflicting weak observation
        # is replaced by the strong one with probability 0.35.
        self.flip[9:, 11:] = 0.35
        out = audit.expected(self.flip, self.choice, self.side)

        def majority(rel, n):
            same = (1 + 0.6 * 0.25 * rel) / 2
            return sum(
                comb(n, k) * same**k * (1 - same) ** (n - k)
                for k in range(n // 2 + 1, n + 1)
            )

        for case, relation in enumerate((1, 0, -1)):
            for mode, base, weak in (
                (0, 0.7125, 0.25),
                (2, 0.5875, -0.25),
                (3, 0.7125, 0.25),
            ):
                expected = base
                for old in (-1, 1):
                    c = old * relation
                    active = 0.35 * majority(old, 16) * majority(c, 20)
                    expected += 0.5 * active * (0.6 * c - weak) / 4
                np.testing.assert_allclose(
                    out[:, 8, case, mode], expected, rtol=0, atol=1e-13
                )
        np.testing.assert_allclose(out[:, 8, :, 1], 0.7125)
        self.assertGreater(out[0, 8, 0, 0, 0], out[0, 8, 2, 0, 0])

    def test_request_recovery_and_panel_integrity(self):
        questions = np.arange(48).reshape(2, 12, 2).astype(str)
        self.enterContext(patch.object(en, "EN", questions[0]))
        self.enterContext(patch.object(ko, "KO", questions[1]))
        prompt = np.full((96, 2), "train", object)
        pair = np.zeros((96, 2), int)
        permutation = np.random.default_rng(31).permutation(48)
        for edge, lang, version, side in np.ndindex(6, 2, 2, 2):
            j = 48 + permutation[8 * edge + 4 * lang + 2 * version + side]
            pair[j] = (6 + edge, 6 + (edge + 1) % 6)
            q = ("Request: ", "요청: ")[lang] + questions[lang, pair[j, side], version]
            prompt[j] = ["first\nsecond\n" + q, "second\nfirst\n" + q]
        data = {"prompt": prompt, "pair": pair, "flip": self.flip}
        side = self.side[np.argsort(permutation)]
        np.testing.assert_array_equal(audit.requested(data), side)
        policy = {"choice": self.choice}
        rate = audit.expected(self.flip, self.choice, side)
        result = audit.verify(data, policy, {"side": side, "rate": rate})
        self.assertTrue(result["passed"])
        self.assertEqual(result["maxError"], 0)
        with self.assertRaisesRegex(ValueError, "side"):
            audit.verify(data, policy, {"side": 1 - side, "rate": rate})
        rate[1, 2, 2, 2, 0] += 1e-8
        with self.assertRaisesRegex(ValueError, "hit"):
            audit.verify(data, policy, {"side": side, "rate": rate})
        prompt[48, 0] = prompt[49, 0] + "bad"
        with self.assertRaises(ValueError):
            audit.requested(data)

    def test_invalid_override_or_decision(self):
        self.flip[0, 10] = 0.5
        with self.assertRaises(ValueError):
            audit.transitions(self.flip)
        self.choice[0, 1, 3, 1] = 2
        with self.assertRaisesRegex(ValueError, "decisions"):
            audit.expected(self.flip, self.choice, self.side)
