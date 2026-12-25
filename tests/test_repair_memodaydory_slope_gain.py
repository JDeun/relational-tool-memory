"""Scalar checks of grouped negative derivatives on artificial paired states."""

import math
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_gain import gains


def fixture():
    rng = np.random.default_rng(183)
    state = rng.normal(size=(64, 7)).astype(np.float32)
    grad = rng.normal(size=state.shape).astype(np.float32)
    margin = rng.normal(size=64).astype(np.float32)
    a = rng.uniform(-2, 2, size=64)
    a[::5] = 0
    order = rng.permutation(64)
    inputs = state, grad, margin, a, order // 8, order % 4
    vector = rng.normal(size=7)
    params = {
        "vector": (vector / np.linalg.norm(vector)).astype(np.float32),
        "direct": rng.normal(size=7).astype(np.float32),
        "mean": np.asarray(-0.375, np.float32),
    }
    return inputs, params


def scalar(inputs, params):
    result = np.zeros((8, 4, 2, 3))
    for h, grad, margin, a, scenario, bit in zip(*inputs, strict=True):
        norm = max(math.hypot(*h), 1e-12)
        write = math.fsum(
            float(x) * float(y) for x, y in zip(grad, params["vector"], strict=True)
        )
        proxy = (
            math.fsum(
                float(x) * float(y) for x, y in zip(h, params["direct"], strict=True)
            )
            / norm
        )
        for label in (0, 1):
            residual = label - 1 / (1 + math.exp(-float(margin)))
            for method, slope in enumerate((write, float(params["mean"]), proxy)):
                result[scenario, bit, label, method] += residual * a * slope
    return result


class TestSlopeGain(unittest.TestCase):
    def test_scalar_and_arbitrary_order(self):
        inputs, params = fixture()
        expected = scalar(inputs, params)
        result = gains(inputs, params)
        self.assertEqual(result.shape, (8, 4, 2, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=1e-13)
        order = np.random.default_rng(32).permutation(64)
        reordered = tuple(value[order] for value in inputs)
        np.testing.assert_allclose(
            gains(reordered, params), expected, atol=1e-14, rtol=1e-13
        )

    def test_extreme_margins_and_clamped_states(self):
        inputs, params = fixture()
        h, grad, m, a, scenario, bit = inputs
        h.fill(0)
        grad.fill(0)
        params["vector"].fill(0)
        params["vector"][0] = 1
        params["direct"].fill(0)
        params["direct"][0] = 4
        a.fill(0)
        a[0] = 2
        grad[0, 0] = 3
        h[0, 0] = 1e-14
        i, b = scenario[0], bit[0]
        for sign, label in ((1, 1), (-1, 0)):
            m[0] = sign * 120
            with np.errstate(all="raise"):
                result = gains(inputs, params)
            small = sign * 2 * math.exp(-120)
            expected = np.array([3, -0.375, 4 * float(h[0, 0]) / 1e-12])
            np.testing.assert_allclose(
                result[i, b, label], small * expected, rtol=1e-14, atol=0
            )
            np.testing.assert_allclose(
                result[i, b, 1 - label], -sign * 2 * expected, rtol=1e-14, atol=0
            )
            self.assertEqual(np.count_nonzero(result), 6)
        h.fill(0)
        self.assertFalse(gains(inputs, params)[..., 2].any())
        a.fill(0)
        self.assertFalse(gains(inputs, params).any())

    def test_identical_paired_rows_cancel_with_opposite_amplitudes(self):
        inputs, params = fixture()
        h, grad, m, a, scenario, bit = inputs
        ix = np.lexsort((bit, scenario))
        for x in (h, grad, m):
            x[ix[1::2]] = x[ix[::2]]
        a[ix[1::2]] = -a[ix[::2]]
        self.assertFalse(gains(inputs, params).any())

    def test_reject_invalid_arrays_and_pair_counts(self):
        inputs, params = fixture()
        for j, x in enumerate(inputs):
            for bad in (None, x[:-1], x.astype(np.int32)):
                with self.assertRaises(ValueError):
                    gains(inputs[:j] + (bad,) + inputs[j + 1 :], params)
            for value in (np.nan, np.inf) if j < 4 else (-1, 8 if j == 4 else 4):
                changed = x.copy()
                changed[0] = value
                with self.assertRaises(ValueError):
                    gains(inputs[:j] + (changed,) + inputs[j + 1 :], params)
        badbit = inputs[-1].copy()
        badbit[0] = (badbit[0] + 1) % 4
        with self.assertRaises(ValueError):
            gains((*inputs[:-1], badbit), params)
        for bad in (
            None,
            {},
            dict(params, direct=np.zeros(7)),
            dict(params, mean=np.zeros(1, np.float32)),
            dict(params, vector=np.full(7, np.nan, np.float32)),
        ):
            with self.assertRaises(ValueError):
                gains(inputs, bad)
        inputs[3][:] = np.finfo(np.float64).max
        params["mean"][...] = 4
        with self.assertRaises(ValueError):
            gains(inputs, params)
