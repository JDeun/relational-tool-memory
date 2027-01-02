"""Synthetic readers isolating orientation, single signs and sign correlations."""

import unittest

import numpy as np
import rtm_repair_axisprobe_holdout as holdout
import rtm_repair_iodelta_bank as bank
import rtm_repair_pairaudit_verify as audit
from rtm_repair_casewrite_tools import library


def fixture():
    data = {}
    panel = audit.src.prev.prev.panel
    data["historyIndex"], data["history"], data["historyExample"] = panel(
        bank.SUPPORT, bank.SUPPORT_TEXT, None
    )
    data["index"], data["prompt"], data["example"] = panel(
        holdout.INPUTS, holdout.TEMPLATES, 707223
    )
    data["inputs"], data["outputs"] = library()
    return data


class PairedVerification(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.idx = self.data["index"]
        self.en = np.flatnonzero(self.idx[:, 1] == 0)[0]
        self.ko = np.flatnonzero(self.idx[:, 1] == 1)[0]
        truth = 1 - 2 * self.idx[:, 2]
        self.choice = np.zeros((2, 4, 13, 64), dtype=np.int8)
        for i, (f0, f1) in enumerate(audit.LABELS):
            self.choice[:, i, 0] = truth
            self.choice[:, i, 8] = truth * f0
            self.choice[:, i, 12] = truth * f1
            self.choice[:, i, 2] = truth * f0 * f1
        self.result = audit.expected(self.choice, self.idx)

    def test_responses_and_pairing(self):
        policy = audit.src.observe(self.data)
        np.testing.assert_array_equal(audit.replay(self.data, policy), self.idx)
        for name in ("historyReply", "diagnosticReply", "liveReply"):
            reply = policy[name].copy()
            reply.flat[0] = "!"
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.replay(self.data, {**policy, name: reply})
        # Swap two individual requests with their replies intact, so both
        # still replay correctly but no longer share their partner's input.
        select = np.flatnonzero(
            (self.idx[:, 0] == 2) & (self.idx[:, 1] == 0) & (self.idx[:, 2] == 1)
        )
        for name in ("prompt", "example"):
            self.data[name][select] = self.data[name][select[::-1]]
        policy["liveReply"][:, select] = policy["liveReply"][:, select[::-1]]
        with self.assertRaisesRegex(ValueError, "paired"):
            audit.replay(self.data, policy)

    def test_budget_and_diagnostic_errors(self):
        mass, direct = audit.frequencies()
        self.assertEqual(mass.dtype.kind, "i")
        np.testing.assert_array_equal(
            mass[..., 3, :, :].sum((-1, -2)), audit.DEN * 3 // 4
        )
        self.assertFalse(direct[..., [0, 1, 2, 4]].any())
        results = self.result["rate"]
        for i, q in enumerate((0, 0.05, 0.30, 0.50, 1)):
            old = 0.9 - 0.8 * q
            for j, p in enumerate((0, 0.10, 0.30, 0.50, 1)):
                good = 1 - p
                expected = [
                    old,
                    good,
                    good**2 + 2 * good * p * old,
                    0.75 * old + 0.25 * good,
                    old,
                ]
                np.testing.assert_allclose(
                    results[1, i, j, :, 0, 0, self.ko], expected, atol=1e-14
                )
                self.assertAlmostEqual(
                    self.result["distinctLive"][0, i, j, 0, 0, self.en],
                    (old + good) / 2,
                )
                self.assertAlmostEqual(
                    results[1, i, j, 3, 1, 4, self.ko], 0.375 + good / 4
                )

    def test_label_signs_and_correlations(self):
        rates = self.result["rate"]
        np.testing.assert_array_equal(
            rates[0][..., self.idx[:, 1] == 0], rates[1][..., self.idx[:, 1] == 0]
        )
        for i, q in enumerate((0, 0.05, 0.30, 0.50, 1)):
            old_sign = 0.8 - 1.6 * q
            for j, p in enumerate((0, 0.1, 0.3, 0.5, 1)):
                fresh_sign = 1 - 2 * p
                for single in (8, 12):
                    self.assertAlmostEqual(rates[0, i, j, 0, 1, single, self.en], 1 - p)
                    self.assertAlmostEqual(
                        rates[0, i, j, 1, 0, single, self.ko], 0.5 + fresh_sign / 4
                    )
                    self.assertAlmostEqual(rates[1, i, j, 0, 0, single, self.ko], 0.5)
                    self.assertAlmostEqual(rates[1, i, j, 1, 1, single, self.ko], 0.5)
                # Each local sign is fair in the independent regime. Their
                # product still carries a correlation changed by the repair.
                self.assertAlmostEqual(
                    rates[0, i, j, 0, 0, 2, self.ko], 0.5 + old_sign * fresh_sign**2 / 2
                )
                self.assertAlmostEqual(
                    rates[1, i, j, 0, 0, 2, self.ko],
                    0.5 + old_sign * fresh_sign**2 / 18,
                )
                self.assertAlmostEqual(
                    rates[1, i, j, 4, 0, 2, self.ko], 0.5 + old_sign / 6
                )

    def test_profiles(self):
        np.testing.assert_allclose(self.result["delta"], [[0.25, 0.0]] * 2)
        np.testing.assert_allclose(
            self.result["leave"], np.tile([[0.25, 0.0]], (8, 2, 1))
        )
        language = self.result["language"]
        np.testing.assert_allclose(language[:, :, 0, 0, 8], [[1, 1], [1, 0.5]])
        # Exclude the other internal readers from the direct comparison.
        self.choice[:, :, 12] = self.choice[:, :, 8]
        self.choice[:, :, 8] = 0
        result = audit.expected(self.choice, self.idx)
        np.testing.assert_allclose(result["delta"], [[-0.125, -0.5]] * 2)

    def test_tampering(self):
        policy = audit.src.observe(self.data)
        previous = {"choice": self.choice}

        def run():
            return audit.verify(self.data, previous, policy, self.result)

        result = run()
        self.assertEqual(result["responses"], 192)
        self.assertEqual(result["checked"], 416000)
        self.assertEqual(result["distinctChecked"], 83200)
        for key, value in self.result.items():
            initial = value.flat[0]
            value.flat[0] += 0.01
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            value.flat[0] = initial
