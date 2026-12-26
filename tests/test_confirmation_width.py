import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_width as m
import torch


class WidthTest(unittest.TestCase):
    def test_all_permutations(self):
        b = m.projection_bank()
        p = np.array([0.1, 0.24, 0.6])
        x = torch.zeros(6, 16, dtype=torch.float64)
        perm = np.array(list(itertools.permutations(p)))
        x[:, 4:7] = torch.from_numpy(perm)
        view = m.project(x, b)
        expected = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
        np.testing.assert_allclose(view[0], perm @ expected.T, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            view[0] @ view[0].T, (perm - p.mean()) @ (perm - p.mean()).T, atol=1e-14
        )
        np.testing.assert_allclose(view[1, :, 0], p.sum())
        self.assertFalse(view[1, :, 1].any())
        for j, ix in enumerate(((0, 1), (0, 2), (1, 2))):
            np.testing.assert_array_equal(view[2 + j], perm[:, ix])
        np.testing.assert_allclose(view[5:], np.einsum("ij,sjk->sik", x, b))
        x[:, 4:7] += 0.1
        with self.assertRaises(ValueError):
            m.project(x, b)

    def test_sum_is_removed(self):
        x = torch.zeros(2, 16, dtype=torch.float64)
        x[0, 4:7] = torch.tensor([0.1, 0.14, 0.2])
        x[1, 4:7] = x[0, 4:7] + 0.1
        z = m.project(x, m.projection_bank())
        torch.testing.assert_close(z[0, 0], z[0, 1])
        self.assertNotEqual(z[1, 0, 0], z[1, 1, 0])

    def test_transfer(self):
        b = np.zeros((10, 4, 36, 3))
        b[:, :, 24, 2] = np.arange(4)
        for i in range(4):
            np.testing.assert_array_equal(m.weights(b, False, i)[:, 24], i)
            np.testing.assert_array_equal(m.weights(b, True, i)[:, 24], 1.5)
        b[:, 1, 0, 2] = 1
        with self.assertRaises(AssertionError):
            m.weights(b, True, 0)

    def test_random(self):
        a = m.projection_bank()
        self.assertTrue(torch.equal(a, m.projection_bank()))
        self.assertEqual(len(torch.unique(a, dim=0)), 5)
        for q in a:
            np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-14)
