"""Synthetic tests for posterior confidence after optional inspections."""

import unittest

import numpy as np
from rtm_repair_useagain_check import rebuild

_PAIRS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _expected(w, v, b, t, p, c, n, final):
    observed = (_PAIRS[w][v] * (-1) ** b, _PAIRS[w][1 - v] * (-1) ** t)[:n]
    chosen = tuple(a * z for a, z in zip(_PAIRS[w], _PAIRS[final], strict=True))
    total = correct = 0
    for candidate, prior in zip(_PAIRS, (7 * p, p, 1 - p, 1 - p), strict=True):
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            outcome = (candidate[v] * (-1) ** i, candidate[1 - v] * (-1) ** j)[:n]
            if outcome == observed:
                chance = (
                    prior * (0.8, 0.2)[i] * ((1 - c) * (0.8, 0.2)[j] + c * (i == j))
                )
                total += chance
                if candidate == chosen:
                    correct += chance
    return correct / total


class SelectedPairTrust(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7218)
        self.q = rng.uniform(0.01, 0.99, (4, 16))
        self.estimate = np.linspace(0, 1, 17)
        self.calls = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.state = np.broadcast_to(
            np.arange(4, dtype=np.int8)[None, :, None, None, None, None],
            self.calls.shape,
        ).copy()

    def rebuild(self):
        return rebuild(self.q, self.estimate, self.calls, self.state)

    def test_all_branches(self):
        rng = np.random.default_rng(721801)
        self.calls[..., 1::3] = 1
        self.calls[..., 2::3] = 2
        self.calls[:, :, :, 0, :, 3] = 1
        self.calls[:, :, :, 1, :, 3] = 2
        one = rng.integers(0, 4, self.state[:, :, :, :, :1].shape, dtype=np.int8)
        two = rng.integers(0, 4, self.state.shape, dtype=np.int8)
        self.state[:] = np.where(
            self.calls == 1, one, np.where(self.calls == 2, two, self.state)
        )
        confidence = self.rebuild()
        self.assertEqual(confidence.shape, self.calls.shape)
        self.assertEqual(confidence.dtype, np.float64)
        expected = np.empty_like(confidence)
        for idx in np.ndindex(expected.shape):
            k, w, v, b, t, slot = idx
            expected[idx] = _expected(
                w,
                v,
                b,
                t,
                self.q[w, slot],
                self.estimate[k],
                self.calls[idx],
                self.state[idx],
            )
        np.testing.assert_allclose(confidence, expected, rtol=0, atol=1e-14)

    def test_unspent_signs_and_calibration(self):
        self.q.fill(0.5)
        np.testing.assert_allclose(self.rebuild(), 0.7, rtol=0, atol=1e-15)
        self.calls.fill(1)
        one = self.rebuild()
        self.estimate[:] = self.estimate[::-1]
        np.testing.assert_array_equal(one, self.rebuild())
        np.testing.assert_array_equal(one[..., 0, :], one[..., 1, :])
        self.assertAlmostEqual(one[0, 0, 0, 0, 0, 0], 28 / 34)
        self.assertAlmostEqual(one[0, 0, 0, 1, 0, 0], 7 / 16)

    def test_copied_error_at_zero_prior_mass(self):
        self.estimate.fill(1)
        self.calls.fill(2)
        self.q.fill(0.5)
        baseline = self.rebuild()
        self.q[:, ::2] = 0
        self.q[:, 1::2] = 1
        extreme = self.rebuild()
        np.testing.assert_array_equal(extreme, baseline)
        self.assertAlmostEqual(extreme[0, 0, 0, 0, 0, 0], 28 / 29)
        self.assertEqual(extreme[0, 0, 0, 0, 1, 0], 0)
        self.state.fill(0)
        self.assertAlmostEqual(self.rebuild()[0, 2, 0, 0, 0, 1], 0.8)

    def test_reject_lookahead(self):
        self.calls[0, 0, 0, 0, :, 0] = 1
        with self.assertRaises(ValueError):
            self.rebuild()
        self.calls.fill(1)
        self.calls[0, 0, 0, 1, 0, 0] = 2
        with self.assertRaises(ValueError):
            self.rebuild()
        self.calls.fill(1)
        self.state[0, 0, 0, 0, 1, 0] = 2
        with self.assertRaises(ValueError):
            self.rebuild()
        self.calls.fill(0)
        self.state.fill(0)
        with self.assertRaises(ValueError):
            self.rebuild()

    def test_invalid_values(self):
        for field, invalid in (
            ("q", np.nan),
            ("estimate", 1.5),
            ("calls", 3),
            ("state", -1),
        ):
            array = getattr(self, field)
            before = array.flat[0]
            array.flat[0] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.rebuild()
            array.flat[0] = before
        with self.assertRaises(ValueError):
            rebuild(self.q, self.estimate, self.calls[..., 0], self.state)
