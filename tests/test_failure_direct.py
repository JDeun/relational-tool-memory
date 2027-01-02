"""Independent sequential check of the diagnostic model average on invented data."""

import unittest
from itertools import combinations, product

import numpy as np
from failure_direct import Direct


def history():
    return np.array(
        [
            [i & 1, (i >> 1) & 1, i // 8 % 2, i // 6 % 2, i % 3, i % 2, i % 4 < 2]
            for i in range(24)
        ],
        dtype=int,
    )


def reference(past, query, mean):
    # Compute segment probabilities one query at a time by multiplying
    # predictive probabilities, instead of using batch count identities.
    def segment(rows):
        joint = np.zeros(3)
        for pair, parity, c in product(
            combinations(range(4), 2), (True, False), (0.25, 1.0, 4.0, 16.0)
        ):
            i, j = pair

            def key(row, i=i, j=j, parity=parity):
                return row[i] ^ row[j] if parity else (row[i], row[j])

            post = {}
            likelihood = 1.0
            for row in rows:
                alpha = post.setdefault(key(row), mean * c)
                likelihood *= alpha[row[4]] / alpha.sum()
                alpha[row[4]] += 1
            alpha = post.get(key(query), mean * c)
            joint += likelihood * alpha / alpha.sum()
        return joint / 48

    joint = segment(past)
    for n in range(4, 13):
        joint += segment(past[:-n]).sum() * segment(past[-n:]) / 9
    return joint / joint.sum()


class TestDirect(unittest.TestCase):
    def test_sequential_and_emission(self):
        train = history()
        train[:6, 4] = 0
        past = history()
        past[16:, 4] = 2
        q = np.array([0, 1, 1, 1])
        mean = np.array([12.5, 6.5, 6.5]) / 25.5
        expected = reference(past, q, mean)
        emission = np.full((3, 2, 2), 0.5)
        for row in train:
            emission[tuple(row[4:])] += 1
        emission /= emission.sum(axis=(1, 2), keepdims=True)
        result = Direct(train[None]).predict(past[None], q[None])
        self.assertEqual(result.shape, (1, 3, 2, 2))
        np.testing.assert_allclose(
            result[0], expected[:, None, None] * emission, atol=1e-13, rtol=0
        )

    def test_relabel_and_batch(self):
        data = history()
        q = np.array([1, 1, 1, 0])
        other = data[:, [2, 1, 3, 0, 4, 5, 6]].copy()
        other[:, 1] ^= 1
        changed = q[[2, 1, 3, 0]].copy()
        changed[1] ^= 1
        model = Direct(data[None])
        result = model.predict(np.stack([data, other]), np.stack([q, changed]))
        np.testing.assert_allclose(result[1], result[0], atol=1e-13)
        np.testing.assert_allclose(result.sum(axis=(1, 2, 3)), 1.0)
        self.assertTrue(np.all(result > 0))

    def test_reversal(self):
        model = Direct(history()[None])
        a = np.zeros((2, 24, 7), dtype=int)
        a[1, 16:, 4] = 2
        result = model.predict(a, np.zeros((2, 4), dtype=int)).sum(axis=(2, 3))
        self.assertGreater(result[0, 0], 0.95)
        self.assertGreater(result[1, 2], 0.90)

    def test_parity_transfer(self):
        model = Direct(history()[None])
        data = np.zeros((1, 24, 7), dtype=int)
        data[0, :, :2] = np.tile([[0, 0], [0, 1], [1, 0]], (8, 1))
        data[0, :, 4] = data[0, :, 0] ^ data[0, :, 1]
        result = model.predict(data, np.array([[1, 1, 0, 0]])).sum(axis=(2, 3))
        self.assertGreater(result[0, 0], 0.65)

    def test_validation(self):
        model = Direct(history()[None])
        bad = history()
        bad[0, 4] = 3
        with self.assertRaises(ValueError):
            model.predict(bad[None], np.ones((1, 4), dtype=int))
        with self.assertRaises(ValueError):
            model.predict(history()[None], np.ones((2, 4), dtype=int))
        with self.assertRaises(ValueError):
            Direct(np.empty((0, 24, 7), dtype=int))
