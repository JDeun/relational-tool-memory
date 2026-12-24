"""Hand-computed synthetic attention distributions for the NumPy reference."""

import unittest

import numpy as np
from rtm_repair_memodaydory_fieldcheck import reference


class FieldCheck(unittest.TestCase):
    def test_independent_fields_with_different_lengths_and_order(self):
        q = np.zeros((2, 1, 9, 1))
        v = np.arange(18.0).reshape(q.shape)
        pairs = [[[0, 1], [4, 4]], [[6, 6], [2, 3]]]
        spans = np.array([pairs, pairs[::-1]], dtype=np.int64)
        last = np.array([7, 8], dtype=np.int64)
        alpha = np.array([[0.5, 0], [0.25, 1]])
        change, before, after = reference(q, q, v, spans, last, alpha)
        for x in (change, before, after):
            self.assertEqual(x.dtype, np.float64)
        self.assertEqual(change.shape, (2, 1, 1))
        self.assertEqual(before.shape, (2, 1, 9))
        self.assertEqual(after.shape, before.shape)
        old = np.array([[1 / 8] * 8 + [0], [1 / 9] * 9])
        new = np.array(
            [
                np.array([3, 3, 6, 6, 6, 4, 0, 4, 0]) / 32,
                np.array([12, 12, 9, 9, 0, 8, 6, 8, 8]) / 72,
            ]
        )
        np.testing.assert_allclose(before[:, 0], old)
        np.testing.assert_allclose(after[:, 0], new)
        np.testing.assert_allclose(
            change[:, 0, 0], ((new - old) * v[:, 0, :, 0]).sum(1)
        )
        np.testing.assert_array_equal(after[..., [5, 7, 8]], before[..., [5, 7, 8]])

    def test_unequal_field_masses_and_local_odds(self):
        q = np.ones((1, 1, 8, 1))
        k = np.log([1, 3, 2, 1, 4, 1, 3, 5]).reshape(q.shape)
        v = np.arange(8.0).reshape(q.shape)
        spans = np.array([[[[1, 2], [4, 4]], [[5, 6], [0, 0]]]], dtype=np.int64)
        alpha = np.array([[0.5, 0.2]])
        _, before, after = reference(q, k, v, spans, np.array([7]), alpha)
        old = np.array([1, 3, 2, 1, 4, 1, 3, 5]) / 20
        new = np.array([4, 2.7, 1.8, 1, 4.5, 0.25, 0.75, 5]) / 20
        np.testing.assert_allclose(before.ravel(), old)
        np.testing.assert_allclose(after.ravel(), new)

    def test_grouped_heads_scaled_logits_and_causal_cutoff(self):
        q = np.zeros((1, 4, 4, 2))
        q[0, :, 2] = np.sqrt(2) * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        k = np.zeros((1, 2, 4, 2))
        k[0, 0, 0, 0] = np.log(2)
        k[0, 1, 1, 1] = np.log(3)
        v = np.zeros_like(k)
        v[0, 0, :2] = [[3, -2], [1, 1]]
        v[0, 1, :2] = [[-5, 7], [1, 2]]
        k[:, :, 3] = v[:, :, 3] = 1e6
        spans = np.array([[[[1, 1], [0, 0]]]], dtype=np.int64)
        change, before, after = reference(
            q, k, v, spans, np.array([2]), np.zeros((1, 1))
        )
        p = np.array(
            [
                [1 / 2, 1 / 4, 1 / 4, 0],
                [1 / 5, 2 / 5, 2 / 5, 0],
                [1 / 5, 3 / 5, 1 / 5, 0],
                [3 / 7, 1 / 7, 3 / 7, 0],
            ]
        )
        expected = p.copy()
        expected[:, 0] += p[:, 1]
        expected[:, 1] = 0
        np.testing.assert_allclose(before[0], p)
        np.testing.assert_allclose(after[0], expected)
        np.testing.assert_allclose(
            change[0], p[:, 1:2] * [[2, -3], [2, -3], [-6, 5], [-6, 5]]
        )

    def test_recipient_with_zero_global_probability(self):
        q = np.ones((1, 1, 6, 1))
        k = np.array([-1001.0, -1000, 0, -1200, -1300, 0]).reshape(q.shape)
        v = np.array([1.0, 4, 10, 9, 7, 2]).reshape(q.shape)
        spans = np.array([[[[0, 1], [2, 2]], [[3, 3], [4, 4]]]], dtype=np.int64)
        alpha = np.array([[1.0, 0.5]])
        with np.errstate(invalid="raise", divide="raise"):
            change, before, after = reference(q, k, v, spans, np.array([5]), alpha)
        np.testing.assert_array_equal(before.ravel(), [0, 0, 0.5, 0, 0, 0.5])
        a = 0.5 / (1 + np.e)
        np.testing.assert_allclose(after.ravel(), [a, 0.5 - a, 0, 0, 0, 0.5])
        self.assertAlmostEqual(change.item(), a + 4 * (0.5 - a) - 5)


if __name__ == "__main__":
    unittest.main()
