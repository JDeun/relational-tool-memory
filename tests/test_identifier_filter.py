"""Exact finite-path reference for the six-audit identifier filter."""

import unittest
from itertools import product

import numpy as np
import rtm_identifier_filter as f


def enumerate_paths():
    # Sum all 3**7 state paths separately for every observed word. Transition
    # probabilities use denominator 10 and emission probabilities denominator 20.
    # Keeping the common denominator outside the sums makes these exact integers.
    paths = np.array(list(product(range(3), repeat=7)), dtype=np.int64)
    trans = np.prod(np.where(paths[:, 1:] == paths[:, :-1], 8, 1), axis=1)
    flip = np.array([1, 10, 19], dtype=np.int64)
    present = flip[paths[:, :6]]
    joint = np.zeros((64, 3), dtype=np.int64)
    for word in range(64):
        bits = [int(digit) for digit in f"{word:06b}"]
        emission = np.prod(np.where(bits, present, 20 - present), axis=1)
        for last in range(3):
            selected = paths[:, 6] == last
            joint[word, last] = (trans[selected] * emission[selected]).sum()
    denominator = 3 * 10**6 * 20**6
    np.testing.assert_equal(joint.sum(), denominator)
    mass = joint.sum(axis=1)
    return mass / denominator, joint / mass[:, None], (joint @ flip) / (20 * mass)


class IdentifierFilter(unittest.TestCase):
    def test_all_ordered_histories_against_every_hidden_path(self):
        h = f.grid()
        self.assertEqual(h.shape, (64, 6))
        self.assertTrue(np.isin(h, (0, 1)).all())
        np.testing.assert_array_equal(h @ [32, 16, 8, 4, 2, 1], np.arange(64))
        actual = f.posterior(h)
        for key, expected in zip(
            ("mass", "state", "q"), enumerate_paths(), strict=True
        ):
            self.assertEqual(actual[key].dtype, np.float64)
            np.testing.assert_allclose(actual[key], expected, rtol=0, atol=1e-15)

    def test_symmetry_and_normalization(self):
        h = f.grid()
        a, b = f.posterior(h), f.posterior(1 - h)
        np.testing.assert_allclose(a["mass"], b["mass"], rtol=0, atol=1e-15)
        np.testing.assert_allclose(a["state"], b["state"][:, ::-1], rtol=0, atol=1e-15)
        np.testing.assert_allclose(a["q"] + b["q"], 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose(a["state"].sum(-1), 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose(a["mass"] @ a["state"], 1 / 3, rtol=0, atol=1e-15)
        self.assertAlmostEqual(a["mass"].sum(), 1)
        self.assertAlmostEqual(a["mass"] @ a["q"], 0.5)

    def test_recent_evidence_matters_at_equal_counts(self):
        q = f.posterior([[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]])["q"]
        self.assertGreater(q[0], 0.5)
        self.assertLess(q[1], 0.5)

    def test_leading_dimensions_and_scalar_input(self):
        h = f.grid()
        flat = f.posterior(h)
        for dtype in (bool, np.int32, np.float32, np.float64):
            batch = h.reshape(2, 8, 4, 6).astype(dtype)
            original = batch.copy()
            grouped = f.posterior(batch)
            single = f.posterior(batch[0, 2, 3])
            for key, expected in flat.items():
                tail = expected.shape[1:]
                self.assertEqual(grouped[key].shape, (2, 8, 4, *tail))
                self.assertEqual(single[key].shape, tail)
                np.testing.assert_allclose(
                    grouped[key].reshape(expected.shape), expected, rtol=0, atol=1e-15
                )
                np.testing.assert_allclose(
                    single[key], expected[11], rtol=0, atol=1e-15
                )
            np.testing.assert_array_equal(original, batch)

    def test_reject_invalid_observations(self):
        for bad in (
            None,
            1,
            [],
            [0] * 5,
            [0] * 7,
            np.zeros((6, 2)),
            ["0"] * 6,
            [0j] * 6,
        ):
            with self.assertRaises(ValueError):
                f.posterior(bad)
        for value in (-1, 2, 0.5, np.nan, np.inf):
            bad = np.zeros((2, 3, 6))
            bad[-1, -1, -1] = value
            with self.assertRaises(ValueError):
                f.posterior(bad)
