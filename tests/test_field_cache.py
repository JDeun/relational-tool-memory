import unittest
from sys import getsizeof

import numpy as np
from field_cache import Cache, full


def dense_reference(w, x):
    # Independent matrix product, without the cache's traversal or its reductions.
    rows = [x]
    for layer in w:
        rows.append(layer @ rows[-1])
    return np.stack(rows)


class TestFieldCache(unittest.TestCase):
    def test_diamond_and_disconnected_branch(self):
        eye = np.eye(3)
        roots = np.eye(4)[:3]
        w = np.stack((eye, eye[[0, 0, 2]], [[0.5, 0.5, 0], eye[2], eye[2]]))
        cache = Cache(w, roots)
        start = cache.values.copy()
        counts = cache.replace(1, 0, eye[1])
        self.assertEqual(
            counts,
            {"visited": 4, "reads": 5, "writes": 4, "reverse": 4, "index_updates": 2},
        )
        # Child zero at level 3 has two changed parents but is evaluated once.
        np.testing.assert_array_equal(cache.values[3, 0], roots[1])
        np.testing.assert_array_equal(cache.values[:, 2], start[:, 2])
        np.testing.assert_array_equal(cache.values[3, 1], start[3, 1])
        cache.replace(1, 0, eye[0])
        self.assertEqual(cache.values.tobytes(), start.tobytes())

    def test_rewired_equal_outputs_persist(self):
        eye = np.eye(3)
        roots = np.eye(4)[:3]
        w = np.stack((eye[[0, 0, 2]], eye, eye))
        cache = Cache(w, roots)
        start = cache.values.copy()
        counts = cache.replace(2, 0, eye[1])
        self.assertEqual(
            counts,
            {"visited": 1, "reads": 1, "writes": 0, "reverse": 0, "index_updates": 2},
        )
        np.testing.assert_array_equal(cache.values, start)
        self.assertEqual(cache.replace(1, 0, eye[2])["visited"], 1)
        np.testing.assert_array_equal(cache.values[3, 0], roots[0])
        counts = cache.replace(1, 1, eye[2])
        self.assertEqual(counts["visited"], 5)
        np.testing.assert_array_equal(cache.values[3, 0], roots[2])
        np.testing.assert_array_equal(cache.values, full(cache.weights, roots))

    def test_no_change_and_tiny_nonzero(self):
        roots = np.eye(4)[:2]
        cache = Cache(np.stack((np.eye(2), np.eye(2))), roots)
        self.assertEqual(sum(cache.replace(1, 1, [0, 1]).values()), 0)
        tiny = 1e-14
        counts = cache.replace(1, 1, [tiny, 1 - tiny])
        self.assertEqual(counts["index_updates"], 1)
        self.assertEqual(counts["writes"], 2)
        self.assertEqual(cache.values[2, 1, 0], tiny)
        counts = cache.replace(1, 1, [0.4, 0.6])
        self.assertEqual(counts["index_updates"], 0)
        self.assertEqual(counts["reads"], 3)

    def test_random_mixed_updates_and_rollback(self):
        rng = np.random.default_rng(486901001)
        for width in (6, 10, 18):

            def row(n=width):
                x = np.zeros(n)
                k = int(rng.choice([1, 2, 3, n]))
                x[rng.choice(n, size=k, replace=False)] = rng.random(k)
                return x / x.sum()

            weights = np.array([[row() for _ in range(width)] for _ in range(7)])
            roots = np.eye(4)[rng.integers(4, size=width)]
            cache = Cache(weights, roots)
            initial = cache.values.tobytes()
            history = []
            for _ in range(40):
                i = int(rng.integers(7))
                j = int(rng.integers(width))
                history.append((i, j, weights[i, j].copy(), cache.values.tobytes()))
                weights[i, j] = row()
                count = cache.replace(i + 1, j, weights[i, j])
                self.assertLessEqual(count["visited"], 1 + (6 - i) * width)
                self.assertLessEqual(count["writes"], count["visited"])
                np.testing.assert_allclose(
                    cache.values, dense_reference(weights, roots), rtol=0, atol=1e-14
                )
                np.testing.assert_array_equal(cache.values, full(weights, roots))
            for i, j, prev, saved in reversed(history):
                cache.replace(i + 1, j, prev)
                self.assertEqual(cache.values.tobytes(), saved)
            self.assertEqual(cache.values.tobytes(), initial)

    def test_validation_and_ownership(self):
        roots = np.eye(4)[:2].copy()
        w = np.eye(2)[None].copy()
        cache = Cache(w, roots)
        self.assertTrue(cache.values.flags.owndata and cache.weights.flags.owndata)
        self.assertGreater(
            cache.footprint(), getsizeof(cache.values) + getsizeof(cache.weights)
        )
        self.assertEqual(cache.footprint(), cache.footprint())
        w.fill(0)
        roots.fill(0)
        original = cache.values.copy()
        np.testing.assert_array_equal(cache.weights, np.eye(2)[None])
        np.testing.assert_array_equal(cache.values[0], np.eye(4)[:2])
        for bad in ([0, 0], [-1, 2], [1, np.nan], [1], [0, np.inf]):
            with self.assertRaises(ValueError):
                cache.replace(1, 1, bad)
        for i, j in ((0, 1), (2, 0), (1, -1), (1, 2)):
            with self.assertRaises(IndexError):
                cache.replace(i, j, [1, 0])
        np.testing.assert_array_equal(cache.values, original)
        with self.assertRaises(ValueError):
            full(w, roots)


if __name__ == "__main__":
    unittest.main()
