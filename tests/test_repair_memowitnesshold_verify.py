"""Synthetic checks for the witness holdout verifier."""

import unittest

import numpy as np
import rtm_repair_memowitnesshold_verify as p
from rtm_repair_memofixedmix_integrate import integrate
from test_repair_memowitness_check import aliased


class WitnessHold(unittest.TestCase):
    def setUp(self):
        runs, witness = aliased()
        self.d = {"runs": runs, "witness": witness}
        self.base = np.zeros((2, 3, 64, 2, 2, 2, 18), np.int8)
        # Record zero distinguishes the versions at both time orders.
        for order in (0, 1):
            slot = order
            for h, b in np.ndindex(2, 2):
                self.base[:, :, :, order, h, b, [0, 7]] = 1 - 2 * (h, b)[slot]
        self.flip = np.broadcast_to(
            self.base[..., None, None, :], (*self.base.shape[:-1], 2, 3, 18)
        ).copy()
        for order in (0, 1):
            self.flip[:, :, :, order, :, :, order, :, 0] *= -1
        self.x = {"base": self.base, "flip": self.flip}

    def result(self):
        y = integrate(self.base, self.flip)
        return {
            **y,
            "returns": self.d["runs"][:, :2, 1:].astype(np.int64),
            "summary": y["groups"].mean((1, 2)),
        }

    def test_independent_counts(self):
        fresh = p.verify(self.d, self.x, self.result())
        self.assertEqual(set(fresh), {"groups", "changed", "summary", "returns"})
        # The retained input is equally often old and recent, with
        # mean error 21%. A recheck replaces it with probability 1/2.
        np.testing.assert_allclose(fresh["summary"][:, 7], 0.79, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            fresh["groups"][0, 0, :, 0],
            (0.79 + 1 - np.array([0, 0.1, 0.25, 0.45])) / 2,
            atol=1e-12,
            rtol=0,
        )

    def test_replay_only_observed_inputs(self):
        row = (
            "tool",
            ("one", "two"),
            (lambda x, y, z: x, lambda x, y, z: 10001 if x == 1 else x),
            (1, 2, 3),
            (4, 5, 6),
            (),
            (1, 10001, 4, 4),
        )
        runs = self.d["runs"]
        np.testing.assert_array_equal(
            p._replay(runs, [row] * 64), runs[:, :2, 1:].astype(np.int64)
        )
        for bad in ((0, 0, 0), (1, 0, 2)):
            x = runs.copy()
            x[bad] = "-1"
            with self.assertRaises(ValueError):
                p._replay(x, [row] * 64)

    def test_forged_alias_or_control(self):
        # First try switching the other record depending on a hidden alias.
        self.flip[1, 0, 3, 0, 1, 1, 0, 2, 2] = 1
        with self.assertRaises(AssertionError):
            p.verify(self.d, self.x, self.result())
        self.flip[1, 0, 3, 0, 1, 1, 0, 2, 2] = 0
        # Switching the aliased record must retain every method.
        self.flip[1, 1, 5, 1, :, :, 0, 1, 3] = 1
        with self.assertRaises(AssertionError):
            p.verify(self.d, self.x, self.result())
        self.flip[1, 1, 5, 1, :, :, 0, 1, 3] = 0
        for col in (7, 12):
            self.flip[1, 1, 5, 1, :, :, 1, 1, col] = 1
            with self.assertRaises(AssertionError):
                p.verify(self.d, self.x, self.result())
            self.flip[1, 1, 5, 1, :, :, 1, 1, col] = self.base[1, 1, 5, 1, :, :, col]

    def test_changed_archive(self):
        for key in ("returns", "changed", "groups", "summary"):
            y = self.result()
            y[key].flat[0] += 1
            with self.assertRaises(AssertionError):
                p.verify(self.d, self.x, y)
        self.d["witness"] *= -1
        with self.assertRaises(AssertionError):
            p.verify(self.d, self.x, self.result())
