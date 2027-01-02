"""Synthetic follow-up policies with known controls and correction costs."""

import unittest

import numpy as np
from rtm_repair_deferkeep_counts import totals


class DeferKeepCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(149)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.mix = np.array(
            [
                [70, 10, 10, 10],
                [100, 0, 0, 0],
                [80, 0, 10, 10],
                [50, 30, 10, 10],
                [0, 0, 50, 50],
            ],
            np.int8,
        )
        self.noise = np.array([0, 10, 20, 30, 50], np.int8)
        self.choice = np.zeros((2, 4, 2, 2, 14, 25, 128), np.int8)
        self.state = np.zeros((4, 2, 2, 14, 16), np.int8)
        self.passed = np.ones(2, bool)

    def calculate(self):
        return totals(
            self.choice, self.state, self.index, self.mix, self.noise, self.passed
        )

    def test_reference_averages(self):
        self.choice[:] = self.rng.integers(-1, 2, self.choice.shape, dtype=np.int8)
        self.state[:] = self.rng.integers(0, 9, self.state.shape, dtype=np.int8)
        out = self.calculate()
        self.assertEqual(
            set(out), {"world", "mean", "quality", "delta", "leave", "accepted", "both"}
        )
        self.assertEqual(out["leave"].shape, (8, 5, 5, 2, 6))
        hits = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        world = hits.mean((2, 6))
        np.testing.assert_array_equal(out["world"], world)
        signs = np.array(
            [
                (1, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (0, 1),
                (1, 0),
                (0, -1),
                (-1, 0),
                (0, 0),
            ]
        )[self.state]
        fractions = np.stack([(signs == s).mean((1, 4, 5)) for s in (1, -1, 0)], -1)
        for i, j in np.ndindex(5, 5):
            w = self.mix[i].astype(float)
            e = [100 - int(self.noise[j]), int(self.noise[j])]
            mean = np.average(np.average(world, axis=1, weights=w), axis=1, weights=e)
            quality = np.average(
                np.average(fractions, axis=0, weights=w), axis=0, weights=e
            )
            np.testing.assert_allclose(out["mean"][i, j], mean, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                out["quality"][i, j], quality, atol=1e-14, rtol=0
            )
            for m, r in enumerate(mean):
                controls = [
                    r[11, 23],
                    r[10, 23],
                    max(r[:11, 23]),
                    max(r[:, 0]),
                    max(r[:, 24]),
                    r[:, 1:23].max(),
                ]
                np.testing.assert_allclose(
                    out["delta"][i, j, m], r[12, 23] - controls, atol=1e-14, rtol=0
                )

    def test_inclusive_one_point_and_restoration(self):
        # Two ties become hits everywhere and another becomes a hit with
        # probability 0.70 * 0.80. The exact gap is 2.56 / 256.
        i, j, k = [np.flatnonzero(self.index[:, 0] == g)[0] for g in (0, 1, 2)]
        self.choice[..., 12, 23, [i, j]] = self.truth[[i, j]]
        self.choice[:, 0, :, 0, 12, 23, k] = self.truth[k]
        out = self.calculate()
        np.testing.assert_array_equal(out["delta"][0, 2], 0.01)
        self.assertTrue(out["both"].all())
        self.choice[1, 0, 0, 0, 12, 23, k] = 0
        out = self.calculate()
        self.assertTrue(out["accepted"][0].all())
        self.assertFalse(out["accepted"][1].any())
        self.assertFalse(out["both"].any())
        self.passed[0] = False
        self.assertFalse(self.calculate()["accepted"].any())

    def test_record_safety_separate_constraints(self):
        self.choice[..., 12, 23, :] = self.truth
        self.state[..., 0, :] = 2
        self.state[..., 12, :] = 3
        self.assertTrue(self.calculate()["both"].all())
        # Higher reversal rate, without any extra abstentions.
        self.state[..., 12, :] = 1
        self.assertFalse(self.calculate()["accepted"].any())
        # Fewer reversals but more abstentions.
        self.state[..., 12, :] = 4
        self.assertFalse(self.calculate()["accepted"].any())
        # A worse sensitivity condition still passes when the main one is safe.
        self.state[..., 12, :] = 0
        self.state[2:, :, :, 12, :] = 1
        self.assertTrue(self.calculate()["both"].all())

    def test_omission_reselects_direct_and_internal_controls(self):
        self.choice[..., 12, 23, :] = self.truth
        # Policy 13 is excluded only from the best prior-policy comparison.
        self.choice[..., 13, 23, :] = self.truth
        for a, b in (
            ((1, 23), (8, 23)),
            ((13, 0), (2, 0)),
            ((3, 24), (13, 24)),
            ((13, 1), (10, 22)),
        ):
            for (p, r), g in ((a, 2), (b, 5)):
                self.choice[..., p, r, :] = np.where(
                    self.index[:, 0] == g, 0, self.truth
                )
        out = self.calculate()
        np.testing.assert_array_equal(out["delta"][..., 2:], 1 / 16)
        np.testing.assert_array_equal(out["leave"][[2, 5], ..., 2:], 0)
        np.testing.assert_array_equal(out["leave"][1, ..., 2:], 1 / 14)
        np.testing.assert_array_equal(
            out["both"], [True, True, False, False, False, False]
        )

    def test_reject_bad_inputs(self):
        for arr in (self.state, self.choice, self.noise, self.mix, self.index):
            before = arr.flat[0]
            arr.flat[0] = 99
            with self.assertRaises(ValueError):
                self.calculate()
            arr.flat[0] = before
