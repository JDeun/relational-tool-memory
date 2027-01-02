import unittest

import numpy as np
from rtm_dialog_enumerate import best_row, check, label_matrix, values


class Exact(unittest.TestCase):
    def test_conditional(self):
        first = np.array([0, 0, 1, 1])
        second = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
        labels = label_matrix([(j, j) for j in range(4)])
        scores, action, _ = best_row(first, second, labels)
        np.testing.assert_array_equal(scores[:, 2], [1, 2, 3, 4])
        self.assertEqual(action, {0: 0, 1: 1})
        check(first, second, labels, scores)

    def test_tied_pair(self):
        labels = label_matrix([(0, 0), (1, 0), (1, 0), (1, 2)])
        a = values(np.array([[0, 0, 0, 0], [1, 2, 3, 4]]), labels)
        np.testing.assert_array_equal(a, [[3, 3, 2, 1], [4, 4, 4, 4]])

    def test_sparse(self):
        rng = np.random.default_rng(511109901)
        for n in (1, 3, 13):
            labels = label_matrix(
                list(zip(rng.integers(4, size=n), rng.integers(2, size=n), strict=True))
            )
            first = rng.integers(6, size=n)
            second = rng.integers(8, size=(7, n))
            scores, _, _ = best_row(first, second, labels)
            check(first, second, labels, scores)
