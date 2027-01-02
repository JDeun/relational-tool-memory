import unittest

import numpy as np
from rtm_kv_delta import attention, certificate, replace_row


class TestCausalDelta(unittest.TestCase):
    def test_unchanged_kv(self):
        witness = certificate()["value_only"]
        np.testing.assert_allclose(witness["before"], [[0], [1.5], [3]])
        np.testing.assert_allclose(witness["after"], [[3], [3], [4]])
        self.assertEqual(witness["fallback_rows"], [])

    def test_every_position_and_reversal(self):
        rng = np.random.default_rng(507109901)
        for n, d, e in [(1, 1, 1), (8, 4, 3), (17, 8, 5)]:
            x = [rng.normal(size=(n, w)) for w in (d, d, e)]
            cache = attention(*x)
            for i in range(n):
                trial = [m.copy() for m in x]
                for m in trial:
                    m[i] = rng.normal(size=m.shape[1])
                edited = replace_row(*x, *cache, i, *(m[i] for m in trial))
                restored = replace_row(*trial, *edited[:2], i, *(m[i] for m in x))
                for result, full, original, back in zip(
                    edited[:2], attention(*trial), cache, restored[:2], strict=True
                ):
                    np.testing.assert_array_equal(result[:i], original[:i])
                    np.testing.assert_allclose(result, full, rtol=0, atol=1e-11)
                    np.testing.assert_allclose(back, original, rtol=0, atol=1e-11)

    def test_dominant_removal(self):
        for peak in (8.0, 1000.0, 1e15):
            q = np.ones((3, 1))
            k = np.array([[peak], [0.0], [0.0]])
            v = np.array([[99.0], [2.0], [4.0]])
            new, z, mask = replace_row(
                q, k, v, *attention(q, k, v), 0, [1.0], [-peak], [5.0]
            )
            self.assertEqual(mask.tolist(), [False, True, True])
            k[0], v[0] = -peak, 5.0
            full, norm = attention(q, k, v)
            np.testing.assert_array_equal(new, full)
            np.testing.assert_array_equal(z, norm)

    def test_large_new_logit(self):
        q = np.ones((3, 1))
        k = np.zeros((3, 1))
        v = np.array([[2.0], [4.0], [9.0]])
        y, z, mask = replace_row(
            q, k, v, *attention(q, k, v), 0, [1.0], [1000.0], [7.0]
        )
        np.testing.assert_array_equal(y, np.full((3, 1), 7.0))
        np.testing.assert_array_equal(z, np.full(3, 1000.0))
        self.assertFalse(mask.any())

    def test_invalid_inputs(self):
        a = np.eye(2)
        with self.assertRaises(ValueError):
            attention(a, a[:1], a)
        for i, x in [(-1, a[0]), (2, a[0]), (0, [0, np.nan]), (0, [0.0])]:
            with self.assertRaises(ValueError):
                replace_row(a, a, a, *attention(a, a, a), i, x, a[0], a[0])
