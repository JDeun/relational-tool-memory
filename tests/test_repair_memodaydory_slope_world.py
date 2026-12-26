"""Small synthetic checks of shared draws, sign interventions and isolation."""

import unittest

import numpy as np
from rtm_repair_memodaydory_slope_world import worlds


class TestSlopeWorld(unittest.TestCase):
    def test_reconstruct_draws_and_signs(self):
        n = 17
        rng = np.random.default_rng(81)
        latent = rng.choice([-1, 1], size=(n, 16))
        x = latent[:, None, None, :] + rng.integers(-2, 3, (n, 8, 4, 16))
        future = (latent[:, None, :] + rng.integers(-2, 3, (n, 4, 16))).sum(1)
        j = rng.integers(0, 8, size=n)
        k = (j + rng.integers(1, 8, size=n)) % 8
        names = []
        for name, truth, observed, target in worlds(81, n):
            names.append(name)
            for array in (truth, observed, target):
                self.assertEqual(array.dtype, np.int64)
            self.assertEqual(truth.shape, (n, 8, 4, 16))
            self.assertEqual(observed.shape, truth.shape)
            self.assertEqual(target.shape, (n, 16))
            np.testing.assert_array_equal(
                target, -future if name == "drift" else future
            )
            for row in range(n):
                self.assertNotEqual(j[row], k[row])
                flip = {
                    "clean": (),
                    "one": (j[row],),
                    "largeClean": (),
                    "largeWrong": (j[row],),
                    "otherWrong": (k[row],),
                    "twoWrong": (k[row], j[row]),
                    "drift": (),
                }[name]
                for group in range(8):
                    heavy = group == j[row] and name not in ("one", "clean")
                    original = x[row, group] * (8 if heavy else 1)
                    np.testing.assert_array_equal(truth[row, group], original)
                    np.testing.assert_array_equal(
                        observed[row, group], -original if group in flip else original
                    )
        self.assertEqual(
            names,
            [
                "clean",
                "one",
                "largeClean",
                "largeWrong",
                "otherWrong",
                "twoWrong",
                "drift",
            ],
        )

    def test_proportionality_and_drift(self):
        cases = {name: rest for name, *rest in worlds(0, 9)}
        base, unchanged, target = cases["clean"]
        np.testing.assert_array_equal(unchanged, base)
        large, clean, common = cases["largeClean"]
        altered = (large != base).any(axis=(2, 3))
        np.testing.assert_array_equal(altered.sum(axis=1), np.ones(9, dtype=int))
        np.testing.assert_array_equal(large[altered], 8 * base[altered])
        np.testing.assert_array_equal(clean, large)
        np.testing.assert_array_equal(target, common)
        for current, prior in zip(
            cases["drift"][:2], cases["largeClean"][:2], strict=True
        ):
            np.testing.assert_array_equal(current, prior)
        np.testing.assert_array_equal(cases["drift"][2], -target)
        np.testing.assert_array_equal(
            cases["largeWrong"][1][altered], 8 * cases["one"][1][altered]
        )
        np.testing.assert_array_equal(cases["otherWrong"][1][altered], clean[altered])
        np.testing.assert_array_equal(
            cases["twoWrong"][1][~altered], cases["otherWrong"][1][~altered]
        )

    def test_mutating_outputs_cannot_change_another_condition(self):
        expected = list(worlds(32, 1))
        arrays = [a for _, *record in expected for a in record]
        for j, value in enumerate(arrays):
            for other in arrays[:j]:
                self.assertFalse(np.shares_memory(value, other))
        for (name, *record), (key, *target) in zip(
            worlds(np.int64(32), np.int32(1)), expected, strict=True
        ):
            self.assertEqual(name, key)
            for value, saved in zip(record, target, strict=True):
                np.testing.assert_array_equal(value, saved)
                value.fill(100)
        self.assertFalse(np.array_equal(expected[0][1], next(worlds(33, 1))[1]))

    def test_invalid_arguments(self):
        for bad in (True, False, np.bool_(True), -1, 1.5, "2", None, np.array(2)):
            with self.assertRaises(ValueError):
                worlds(bad, 1)
            with self.assertRaises(ValueError):
                worlds(1, bad)
        with self.assertRaises(ValueError):
            worlds(1, 0)
