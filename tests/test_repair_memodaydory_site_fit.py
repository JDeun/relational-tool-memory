"""Independent small primal checks with fabricated states and labels only."""

import unittest

import numpy as np
from rtm_repair_memodaydory_site_fit import crossfit, fit, predict


def _data(d=7, dtype=np.float32):
    rng = np.random.default_rng(76109)
    x = rng.normal(size=(5, 8, d)).astype(dtype)
    x[0, 1] = 0
    return x, rng.random((5, 8)) < 0.5


def _primal(x, labels):
    design = x.reshape(-1, x.shape[2])
    return np.linalg.solve(
        design.T @ design + np.eye(design.shape[1]),
        design.T @ (2.0 * labels.ravel() - 1),
    )


class SiteFitTest(unittest.TestCase):
    def test_independent_primal_in_every_fold(self):
        for d, dtype in ((7, np.float32), (41, np.float64)):
            x, yes = _data(d, dtype)
            saved = x.copy(), yes.copy()
            answer, relation, directions = crossfit(x, yes)
            for value, width in ((answer, 8), (relation, 4), (directions, d)):
                self.assertEqual(value.shape, (len(x), width))
                self.assertEqual(value.dtype, np.float64)
            state = x.astype(float)
            state /= np.maximum(1e-30, np.linalg.norm(state, axis=2, keepdims=True))
            a, b = state[:, ::2], state[:, 1::2]
            pairs = np.dstack([abs(a - b), a * b])
            for i in range(len(x)):
                keep = np.arange(len(x)) != i
                wa = _primal(state[keep], yes[keep])
                wr = _primal(pairs[keep], yes[keep, ::2] == yes[keep, 1::2])
                coef = fit(x[keep], yes[keep])
                p, r = predict(x[[i]], *coef)
                for actual, expected in (
                    (coef[0], wa),
                    (coef[1], wr),
                    (p[0], answer[i]),
                    (r[0], relation[i]),
                    (answer[i], state[i] @ wa),
                    (relation[i], pairs[i] @ wr),
                    (directions[i], wa / np.linalg.norm(wa)),
                ):
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(x, saved[0])
            np.testing.assert_array_equal(yes, saved[1])

    def test_held_out_labels_do_not_affect_either_head_or_direction(self):
        x, yes = _data()
        ref = crossfit(x, yes)
        for i in range(len(x)):
            edited = yes.copy()
            edited[i, ::2] ^= True  # also flips all four pair labels
            after = crossfit(x, edited)
            for before, new in zip(ref, after, strict=True):
                np.testing.assert_array_equal(before[i], new[i])
                self.assertFalse(np.array_equal(before, new))

    def test_permutation_and_pair_symmetry(self):
        x, yes = _data()
        order = [2, 4, 0, 1, 3]
        rows = [5, 4, 7, 6, 0, 1, 3, 2]
        ref = crossfit(x, yes)
        result = crossfit(x[order][:, rows], yes[order][:, rows])
        expected = ref[0][order][:, rows], ref[1][order][:, [2, 3, 0, 1]], ref[2][order]
        for actual, known in zip(result, expected, strict=True):
            np.testing.assert_allclose(actual, known, atol=1e-12, rtol=1e-12)

    def test_zero_and_balanced_data_do_not_invent_directions(self):
        x, yes = _data()
        for result in crossfit(x * 0, yes):
            np.testing.assert_array_equal(result, 0)
        x[:] = x[1, 0].copy()
        yes[:, ::2] = True
        yes[:, 1::2] = False
        a, r, w = crossfit(x, yes)
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_array_equal(w, 0)
        self.assertTrue((r < 0).all())

    def test_rescale_extreme_finite_rows(self):
        x, yes = _data(3, np.float64)
        x = np.sign(x)
        scaled = x.copy()
        scaled[0] *= np.finfo(float).max
        scaled[1] *= np.nextafter(0.0, 1.0)
        for actual, expected in zip(
            crossfit(scaled, yes), crossfit(x, yes), strict=True
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_rejects_malformed_states_labels_and_coefficients(self):
        x, yes = _data()
        for invalid in (
            x[0],
            x[:0],
            x[:, :6],
            x[:, :, :0],
            x.astype(np.float16),
            x * np.nan,
        ):
            with self.assertRaises(ValueError):
                fit(invalid, yes)
        for invalid in (yes.tolist(), yes.reshape(-1), yes.astype(int), yes[:1]):
            with self.assertRaises(ValueError):
                crossfit(x, invalid)
        with self.assertRaises(ValueError):
            crossfit(x[:1], yes[:1])
        a, r = fit(x[:1], yes[:1])
        for wa, wr in ((a, a), (r, r), (a.astype(np.float32), r), (a, r * np.nan)):
            with self.assertRaises(ValueError):
                predict(x, wa, wr)
