"""Analytic split decisions and noisy replacements for R7974."""

import unittest
from functools import lru_cache
from math import comb

import numpy as np
import rtm_repair_memotransferaccept_verify as v


def lower(old, new):
    def counts(rate):
        return np.array(
            [comb(12, i) * rate**i * (1 - rate) ** (12 - i) for i in range(13)]
        )

    return np.tril(np.outer(counts(old), counts(new)), -1).sum()


@lru_cache(maxsize=1)
def panel():
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    rates = np.asarray(v._RATES) / 20
    errors = np.asarray(v._ERRORS) / 20
    votes = np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8)
    votes[..., 0] = 1 - 2 * np.arange(2)[:, None]
    votes[..., 1] = 1 - 2 * np.arange(2)
    choices = np.zeros((2, 169, 64, 2, 2, 2, 6), np.int8)
    choices[0, ..., 0] = 2
    choices[1, ..., 0] = 1
    tickets = np.zeros((2, 169, 13, 64, 2, 2, 2, 7, 2), np.int8)
    groups = np.full((2, 16, 5, 4, 17, 7), 0.5)
    acceptance = np.empty((2, 5, 4, 7))
    for model, n in enumerate((2, 1)):
        for slot, assigned in enumerate((n, 2 - n)):
            rows = tickets[model, ..., slot]
            # Accept the old slot only if its observed version is zero.
            # The later slot is always accepted, and the direct rule always
            # chooses the later slot and never accepts an earlier one.
            rows[..., 0] = assigned if slot else assigned * (1 - np.arange(2)[:, None])
            rows[..., 1] = assigned
            eligible = (np.arange(13) < (j if slot else i)[:, None])[
                :, :, None, None, None, None
            ]
            rows[..., 3] = assigned * eligible
            if slot:
                rows[..., 4] = assigned
                rows[..., 5] = 2
                rows[..., 6] = 2 * eligible
        for r, (e, f) in enumerate(rates):
            for u, q in enumerate(errors):
                # Uniform true version makes the first record zero half
                # the time, independent of whether the record is wrong.
                past = (n / 2) * np.array([0.5, 1, 0, lower(e, q), 0, 0, 0])
                recent = (1 - n / 2) * np.array([1, 1, 0, lower(f, q), 1, 0, 0])
                recent[5:] = [1, lower(f, q)]
                acceptance[model, r, u] = past + recent
                groups[model, :, r, u, 0] = 1 - e + past * (e - q)
                groups[model, :, r, u, 1] = 1 - f + recent * (f - q)
    baseline = np.full((2, 16, 5, 17, 7), 0.5)
    baseline[..., 0] = groups[:, :, :, 0, :, 1]
    baseline[..., 6] = groups[:, :, :, 0, :, 2]
    x = {"choice": choices, "vote": votes, "profile": profile, "rates": rates}
    b = {"groups": baseline, "returns": np.arange(256).reshape(64, 2, 2)}
    a = {"tickets": tickets, "error": errors}
    y = v._summarize(groups, acceptance)
    return x, b, a, y


class NoisyAcceptance(unittest.TestCase):
    def test_transition(self):
        x, b, a, y = panel()
        result = v.verify(x, b, a, y)
        self.assertEqual(result["acceptance"].shape, (2, 5, 4, 7))
        np.testing.assert_allclose(
            result["acceptance"][:, 0, 0, 0], [0.5, 0.75], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(result["guard"], [-0.12, -0.06], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result["keep"], False)

    def test_invalid_slot(self):
        x, b, a, _ = panel()
        t = a["tickets"].copy()
        t[0, 0, 0, 0, 0, 1, 0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "slot"):
            v._validate(x, b, {**a, "tickets": t})

    def test_audit_and_collision(self):
        x, b, a, _ = panel()
        t = a["tickets"].copy()
        t[0, 0, 0, 0, 0, 1, 0, 3, 0] = 2
        with self.assertRaisesRegex(AssertionError, "audit"):
            v._validate(x, b, {**a, "tickets": t})
        with self.assertRaisesRegex(AssertionError, "collision"):
            v._validate(x, {**b, "returns": np.zeros_like(b["returns"])}, a)

    def test_separate_families_and_guard(self):
        g = np.full((2, 16, 5, 4, 17, 7), 0.5)
        g[..., 0, 0] = 0.55
        g[1, :, :, -1, 0, 2] = 0.58
        summary = v._summarize(g, np.zeros((2, 5, 4, 7)))
        np.testing.assert_array_equal(summary["directPass"], True)
        np.testing.assert_array_equal(summary["keep"], [True, False])
        np.testing.assert_array_equal(summary["superior"], [True, False])
        np.testing.assert_allclose(summary["adjusted"], 8 / 32768)
        np.testing.assert_allclose(summary["againstDirect"], 16 / 32768)
