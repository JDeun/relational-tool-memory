"""Synthetic checks for R5821–26 state coding, local projections and ridge fitting."""

import unittest
from itertools import product
from math import comb

import numpy as np
import rtm_failure_log_kernel as m


def _expanded_fit(features, counts, wins):
    # Solve the primal objective by explicitly repeating every labeled observation.
    rows, labels = [], []
    for i, (n, successes) in enumerate(zip(counts, wins, strict=True)):
        rows.extend([features[i]] * int(n))
        labels.extend([1.0] * int(successes))
        labels.extend([0.0] * int(n - successes))
    d = features.shape[1]
    design = np.vstack((rows, np.sqrt(10.0) * np.eye(d)))
    response = np.r_[np.array(labels) - 0.5, np.zeros(d)]
    beta = np.linalg.lstsq(design, response, rcond=None)[0]
    return np.clip(0.5 + features @ beta, 0.02, 0.98)


class TestFailureLogKernel(unittest.TestCase):
    def test_all_sequences_and_state_multiplicities(self):
        bits = np.array(list(product((False, True), repeat=8)))
        states = list(product(range(5), range(4), range(2)))
        expected = [states.index((sum(b[:4]), sum(b[4:7]), int(b[-1]))) for b in bits]
        ids = m.encode(bits.reshape(16, 4, 4, 8))
        self.assertEqual(ids.shape, (16, 4, 4))
        self.assertIn(ids.dtype.kind, "iu")
        np.testing.assert_array_equal(ids.ravel(), expected)
        np.testing.assert_array_equal(
            np.bincount(ids.ravel()), [comb(4, a) * comb(3, b) for a, b, _ in states]
        )
        signs = 2 * bits.astype(float) - 1
        means = np.column_stack(
            (signs[:, :4].mean(1), signs[:, 4:7].mean(1), signs[:, 7])
        )
        table = m.states()
        self.assertEqual(table.shape, (40, 3))
        np.testing.assert_allclose(table[expected], means, atol=1e-14, rtol=0)
        self.assertEqual(int(m.encode(bits[-1])), 39)

    def test_latest_correction_changes_only_individual_coordinate(self):
        bits = np.random.default_rng(5821).integers(0, 2, size=(43, 8)).astype(bool)
        original = m.encode(bits)
        bits[:, 7] ^= True
        damaged = m.encode(bits)
        np.testing.assert_array_equal(damaged, original ^ 1)
        np.testing.assert_allclose(
            m.states()[damaged], m.states()[original] * [1, 1, -1]
        )
        bits[:, 7] ^= True
        np.testing.assert_array_equal(m.encode(bits), original)

    def test_weighted_kernel_equals_repeated_primal_fit(self):
        rng = np.random.default_rng(5822)
        x = rng.normal(size=(12, 4))
        x[5] = x[2]  # Singular sample Gram matrix even among observed rows.
        counts = np.array([0, 8, 31, 0, 3, 9, 7, 0], float)
        wins = np.array([0, 8, 10, 0, 2, 1, 0, 0], float)
        expected = _expanded_fit(x, counts, wins)
        kernel = x @ x.T
        actual = m.fit(kernel, counts, wins)
        self.assertEqual(actual.shape, (len(x),))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        # Neither unseen states nor rows with zero observations train the model.
        altered = x.copy()
        changed = np.array([0, 3, 7, 8, 9, 10, 11])
        altered[changed] = rng.normal(size=(len(changed), 4))
        updated = m.fit(altered @ altered.T, counts, wins)
        np.testing.assert_allclose(
            updated, _expanded_fit(altered, counts, wins), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            updated[[1, 2, 4, 5, 6]], actual[[1, 2, 4, 5, 6]], atol=1e-12, rtol=0
        )

    def test_center_penalty_and_clipping_on_new_rows(self):
        x = np.array([1.0, 0.0, 10.0, -10.0, -1.0])
        counts = np.array([10.0, 0.0])
        p = m.fit(np.outer(x, x), counts, counts.copy())
        # Ten positive observations give slope 10 * 0.5 / (10 + 10).
        np.testing.assert_allclose(p, [0.75, 0.5, 0.98, 0.02, 0.25], atol=1e-12, rtol=0)
        np.testing.assert_allclose(m.fit(np.zeros((5, 5)), counts, counts.copy()), 0.5)

    def test_tool_specific_reference_projection_and_zero_corners(self):
        rng = np.random.default_rng(5823)
        x = rng.normal(size=(8, 40, 13))
        x[3, 7] = 0
        x[6] = 0
        corners = (0, 1, 6, 7, 32, 33, 38, 39)
        expected = np.zeros((8, 40, 8))
        for tool, col in np.ndindex(8, 8):
            ref = x[tool, corners[col]]
            length_squared = ref @ ref
            if length_squared:
                for row in range(40):
                    expected[tool, row, col] = (x[tool, row] @ ref) / length_squared
        observed = m.project(x)
        self.assertEqual(observed.shape, expected.shape)
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(observed[3, :, 3], 0)
        np.testing.assert_array_equal(observed[6], 0)
        factors = np.arange(1.0, 9.0)[:, None, None]
        np.testing.assert_allclose(m.project(x * factors), observed, atol=1e-12, rtol=0)
