"""Synthetic stratified bilingual panels for the three R8350 decision gates."""

import unittest

import numpy as np
from rtm_repair_memostill_check import budget, main, trust


def batches(group, seed):
    """Materialize all copies, including ties, as explicit input rows."""
    draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    ids = np.argsort(group % 16).reshape(16, 16)
    sampled = np.sort(ids[draw].reshape(4096, 256), axis=1)
    return np.vstack((np.arange(256), sampled))


def summary(gaps):
    bounds = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T
    return {"delta": gaps[0], "interval": bounds}, (gaps[0] >= 0.02) & (
        bounds[:, 0] > 0
    )


def primary(success, group, preserved):
    rates = success[batches(group, 835004)].mean(axis=1)
    controls = np.column_stack((rates[:, 1:6], rates[:, 6:].max(axis=1)))
    z, good = summary(rates[:, :1] - controls)
    z["counts"] = success.sum(axis=0)
    z["improved"] = preserved and good[:4].all()
    z["internal"] = z["improved"] and good[-1]
    return z


def trusted(success, group):
    scores = 0.9 * success[:, 0] + 0.1 * success[:, 1]
    rates = scores[batches(group, 835604)].mean(axis=1)
    controls = np.column_stack((rates[:, 1:4].max(axis=1), rates[:, 4:].max(axis=1)))
    z, good = summary(rates[:, :1] - controls)
    z["counts"] = success.sum(axis=0)
    z["expected"] = scores.mean(axis=0)
    z["sensitivity"] = np.stack(
        [
            ((1 - p) * success[:, 0] + p * success[:, 1]).mean(axis=0)
            for p in (0, 0.25, 0.5, 1)
        ]
    )
    z["loss"] = success[:, 0, 1].mean() - success[:, 0, 0].mean()
    z["improved"] = good[0] and z["loss"] <= 0.02
    z["internal"] = z["improved"] and good[1]
    return z


def allocated(gap, one, two, group):
    rows = batches(group, 835904)

    def count(key, reader):
        rank = np.argsort(key[rows], axis=1, kind="stable")
        requests = np.take_along_axis(rows, rank, axis=1)
        return two[requests[:, :64], reader].sum(1) + one[requests[:, 64:], reader].sum(
            1
        )

    j, h, c = gap.T
    uniform = (0.75 * one[rows, 0] + 0.25 * two[rows, 0]).sum(1)
    values = np.column_stack(
        (
            count(j, 0),
            uniform,
            count(-j, 0),
            count(h, 0),
            count(c, 0),
            count(j, 1),
            count(h, 2),
            count(c, 3),
        )
    )
    controls = np.column_stack((values[:, 1:5], values[:, 5:].max(axis=1)))
    z, good = summary((values[:, :1] - controls) / 256)
    z["counts"] = values[0]
    z["improved"] = good[:2].all()
    z["combined"] = good[:4].all()
    z["internal"] = good.all()
    return z


class TestStillCheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(988)
        self.group = self.rng.permutation(256) % 32

    def test_main_excludes_soft_and_checks_preservation(self):
        s = np.zeros((256, 10), bool)
        s[:, [0, 5]] = True
        z = primary(s, self.group, True)
        out = main(s, self.group, True, z)
        self.assertTrue(out["internal"])
        self.assertEqual(out["delta"][4], 0)
        with self.assertRaises(AssertionError):
            main(s, self.group, False, z)
        s[:, 9] = True
        out = main(s, self.group, True, primary(s, self.group, True))
        self.assertTrue(out["improved"])
        self.assertFalse(out["internal"])

    def test_strata_and_matched_languages(self):
        s = self.rng.random((256, 10)) < 0.65
        s[:, 0] = self.group < 16
        s[:, 1] = self.group % 16 < 8
        z = primary(s, self.group, True)
        out = main(s, self.group, True, z)
        np.testing.assert_array_equal(out["interval"][0], 0)
        z["interval"][5, 0] += 0.03
        with self.assertRaises(AssertionError):
            main(s, self.group, True, z)

    def test_trust_loss_boundary_and_sensitivities(self):
        s = np.zeros((256, 2, 7), bool)
        s[:, :, 0] = True
        s[:, 0, 1] = True
        for losses in (5, 6):
            s[:losses, 0, 0] = False
            z = trusted(s, self.group)
            out = trust(s, self.group, z)
            self.assertEqual(out["loss"], losses / 256)
            self.assertEqual(out["improved"], losses == 5)
            self.assertEqual(out["internal"], losses == 5)
            np.testing.assert_array_equal(out["sensitivity"][:, 1], [1, 0.75, 0.5, 0])

    def test_trust_competitors_reselected(self):
        s = self.rng.random((256, 2, 7)) < 0.5
        z = trusted(s, self.group)
        trust(s, self.group, z)
        z["expected"][0] += 0.01
        with self.assertRaises(AssertionError):
            trust(s, self.group, z)

    def test_budget_copies_ties_and_signed_corrections(self):
        gap = self.rng.integers(5, size=(256, 3)).astype(float)
        one = self.rng.random((256, 4)) < 0.5
        two = self.rng.random((256, 4)) < 0.6
        z = allocated(gap, one, two, self.group)
        budget(gap, one, two, self.group, z)
        z["counts"][1] += 0.25
        with self.assertRaises(AssertionError):
            budget(gap, one, two, self.group, z)

    def test_budget_combined_and_direct_are_independent_controls(self):
        group = np.arange(256) // 8
        benefit = np.arange(256) % 4 == 0
        gap = np.tile((~benefit)[:, None], (1, 3)).astype(float)
        one = np.zeros((256, 4), bool)
        two = one.copy()
        two[:, 0] = benefit
        out = budget(gap, one, two, group, allocated(gap, one, two, group))
        self.assertTrue(out["improved"])
        self.assertFalse(out["combined"])
        gap[:, 1:] = benefit[:, None]
        two[:, 3] = True
        out = budget(gap, one, two, group, allocated(gap, one, two, group))
        self.assertTrue(out["combined"])
        self.assertFalse(out["internal"])

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            main(np.zeros((256, 10), bool), self.group % 16, True, {})
        with self.assertRaises(ValueError):
            trust(np.ones((256, 2, 7), int), self.group, {})
        one = np.zeros((256, 4), bool)
        for bad in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                budget(np.full((256, 3), bad, dtype=float), one, one, self.group, {})
