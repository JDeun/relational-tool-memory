"""Synthetic path populations for the R7197 audit."""

import unittest

import numpy as np
from rtm_repair_stopaudit_counts import totals


class StopAuditCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7197)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.calls = np.zeros((17, 4, 2, 2, 2, 3, 16), np.int8)
        self.state = np.zeros_like(self.calls)
        self.mass = np.zeros((5, 5, 17))
        self.mass[:, :, 0] = 1
        self.bank = np.zeros((2, 4, 68, 128), np.int8)

    def report(self, **changes):
        values = {
            k: getattr(self, k) for k in ("calls", "state", "bank", "mass", "index")
        }
        return totals(**(values | changes))

    def test_endpoint_counts_and_half_ties(self):
        self.bank[0, 0] = self.truth
        self.bank[0, 1] = -self.truth
        self.calls[:] = np.arange(3)[:, None]
        self.state[..., 0, :] = np.arange(4)[:, None, None, None, None]
        self.state[..., 1, :] = np.arange(2)[:, None, None]
        for b, t in np.ndindex(2, 2):
            self.state[:, :, :, b, t, 2, :] = int(b != t)
        out = self.report()
        self.assertEqual(set(out), {"mean", "wrong", "usage"})
        self.assertEqual(out["mean"].shape, (5, 5, 2, 3, 68))
        self.assertEqual(out["wrong"].shape, (5, 5, 3))
        self.assertEqual(out["usage"].shape, (5, 5, 3, 3))
        np.testing.assert_allclose(out["wrong"][:, 0, 0], [0.2, 0, 0.1, 0.4, 0.5])
        np.testing.assert_allclose(out["wrong"][:, :, 1], 0.2)
        np.testing.assert_allclose(out["wrong"][0, :, 2], [0.32, 0.24, 0.16, 0.08, 0])
        np.testing.assert_allclose(out["mean"][:, :, 0, :, 0], 1 - out["wrong"])
        np.testing.assert_array_equal(out["mean"][:, :, 1], 0.5)
        np.testing.assert_array_equal(out["usage"], np.tile(np.eye(3), (5, 5, 1, 1)))

    def test_count_conditioning_and_slots(self):
        self.mass[:] = 0
        self.mass[:, :, 0] = 0.25
        self.mass[:, :, 16] = 0.75
        self.calls[16, ..., :4] = 1
        self.calls[16, ..., 4:] = 2
        self.state[16, ..., :4] = 1
        self.bank[:, 0] = self.truth
        self.bank[:, 1] = -self.truth
        out = self.report()
        for n, prob in enumerate((0.25, 0.1875, 0.5625)):
            np.testing.assert_allclose(out["usage"][..., n], prob)
        np.testing.assert_allclose(out["wrong"], 0.1875)
        np.testing.assert_allclose(out["mean"], 0.8125)

    def test_independent_enumeration(self):
        self.calls[:] = self.rng.integers(0, 3, self.calls.shape)
        self.state[:] = self.rng.integers(0, 4, self.state.shape)
        self.bank[:] = self.rng.integers(-1, 2, self.bank.shape)
        self.mass = self.rng.dirichlet(np.ones(17), size=(5, 5))
        out = self.report()
        np.testing.assert_allclose(out["usage"].sum(-1), 1, atol=1e-14, rtol=0)
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        tickets = np.arange(128)
        for i, j, prior in ((0, 1, [0.7, 0.1, 0.1, 0.1]), (3, 4, [0.5, 0.3, 0.1, 0.1])):
            target = np.zeros((2, 3, 2))
            wrong = np.zeros(3)
            usage = np.zeros((3, 3))
            for k, w, v, b, t in np.ndindex(17, 4, 2, 2, 2):
                probability = (
                    self.mass[i, j, k]
                    * prior[w]
                    / 2
                    * (0.8, 0.2)[b]
                    * ((1 - j / 4) * (0.8, 0.2)[t] + j / 4 * (t == b))
                )
                if probability == 0:
                    continue
                for price in range(3):
                    key = (k, w, v, b, t, price)
                    usage[price] += (
                        probability * np.bincount(self.calls[key], minlength=3) / 16
                    )
                    final = self.state[key]
                    wrong[price] += probability * (
                        (final == 1).mean() + (final >= 2).mean() / 2
                    )
                    for col, reader in enumerate((0, 67)):
                        pred = self.bank[:, final[slots], reader, tickets]
                        score = np.where(pred == 0, 0.5, pred == self.truth)
                        target[:, price, col] += probability * score.mean(1)
            for actual, expected in (
                (out["wrong"][i, j], wrong),
                (out["usage"][i, j], usage),
                (out["mean"][i, j][..., [0, 67]], target),
            ):
                np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)

    def test_invalid_inputs(self):
        for changed in (
            {"calls": self.calls + 3},
            {"state": self.state - 1},
            {"bank": self.bank[:, :, :25]},
            {"mass": self.mass * 0.9},
            {"mass": np.full_like(self.mass, np.nan)},
            {"index": np.zeros_like(self.index)},
        ):
            with self.subTest(key=list(changed)), self.assertRaises(ValueError):
                self.report(**changed)
