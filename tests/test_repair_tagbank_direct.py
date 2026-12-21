import unittest

import numpy as np
import rtm_repair_tagbank_direct as reader


def _bank():
    # Arbitrary synthetic decorations. No operation names or query labels.
    history = np.array(
        [
            (word, word + mark if pol == 0 else mark + word)
            for slot in range(16)
            for pol in (0, 1)
            for word, mark in ((f"casa{slot}", "!"), (f"luna{slot}", "?"))
        ]
    )
    receipts = np.tile([1, 1, -1, -1], 16)
    routes = np.repeat(np.array(list(np.ndindex(8, 2))), 8, axis=0)
    requests = np.array(
        [
            (x, y)
            for i in range(16)
            for x in (f"té{i}", "푸른", "green44", "ζωή")
            for y in (x + "!", "!" + x)
        ]
    )
    return history, requests, routes, receipts


def _h(x, y):
    def common(a, b):
        return next(
            (i for i, (p, q) in enumerate(zip(a, b, strict=False)) if p != q),
            min(len(a), len(b)),
        )

    features = np.array(
        [
            len(x),
            len(y),
            sum(min(x.count(c), y.count(c)) for c in set(x)),
            common(x, y),
            common(x[::-1], y[::-1]),
            sum(map(str.isdigit, x)),
            sum(map(str.isdigit, y)),
        ],
        float,
    )
    features /= len(x) + len(y)
    return features / np.linalg.norm(features)


class DirectControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history, cls.query, cls.route, cls.receipt = _bank()
        cls.reference = reader.scores(cls.history, cls.query, cls.route, cls.receipt)

    def test_character_and_vote(self):
        got = self.reference
        self.assertEqual(got.shape, (len(reader.NAMES), 128))
        self.assertTrue((abs(got) <= 1).all())
        for i, (g, l) in enumerate(self.route):
            start = 4 * (2 * g + l)
            values = np.stack([_h(x, y) for x, y in self.history[start : start + 4]])
            a, b = values[:2].mean(0), values[2:].mean(0)
            d = (a - b) / 2
            z = _h(*self.query[i]) - (a + b) / 2
            self.assertAlmostEqual(
                got[0, i], np.clip(z @ d / (d @ d), -1, 1), places=12
            )
        expected = np.where(abs(got[:-1]) > 1e-12, np.sign(got[:-1]), 0).mean(0)
        np.testing.assert_array_equal(got[-1], expected)
        np.testing.assert_array_equal(np.sign(expected), np.tile([1, -1], 64))

    def test_permutations(self):
        rng = np.random.default_rng(831)
        h = np.concatenate([rng.permutation(4) + 4 * s for s in range(16)])
        q = rng.permutation(128)
        result = reader.scores(
            self.history[h], self.query[q], self.route[q], self.receipt[h]
        )
        np.testing.assert_allclose(result, self.reference[:, q], atol=1e-13, rtol=0)

    def test_global_and_local_receipt_swap(self):
        swapped = reader.scores(self.history, self.query, self.route, -self.receipt)
        np.testing.assert_allclose(swapped, -self.reference, atol=1e-13, rtol=0)
        local = self.receipt.copy()
        local[12:16] *= -1
        changed = reader.scores(self.history, self.query, self.route, local)
        expected = self.reference.copy()
        expected[:, (self.route == [1, 1]).all(1)] *= -1
        np.testing.assert_allclose(changed, expected, atol=1e-13, rtol=0)

    def test_unused_observations_and_coincident_centers(self):
        labels = self.receipt.copy()
        labels[::2] = 0
        dropped = reader.scores(self.history, self.query, self.route, labels)
        damaged = self.history.astype(object)
        damaged[::2] = None
        np.testing.assert_array_equal(
            dropped, reader.scores(damaged, self.query, self.route, labels)
        )
        np.testing.assert_allclose(
            reader.scores(damaged, self.query, self.route, -labels),
            -dropped,
            atol=1e-13,
        )
        same = self.history.copy()
        same[2::4] = same[::4]
        same[3::4] = same[1::4]
        np.testing.assert_array_equal(
            reader.scores(same, self.query, self.route, self.receipt),
            np.zeros_like(dropped),
        )

    def test_moved_and_added_grams(self):
        self.assertNotEqual(
            reader._features("mno", "mno")[3], reader._features("mno", "nom")[3]
        )
        self.assertNotEqual(
            reader._features("mno", "nom")[3], reader._features("mno", "mon")[3]
        )
        self.assertNotEqual(
            reader._features("mno", "nmo")[2], reader._features("mno", "onm")[2]
        )
        self.assertNotEqual(
            reader._features("mno", "omno")[1], reader._features("mno", "mnoo")[1]
        )

    def test_invalid_inputs(self):
        for route, labels in (
            (self.route, -np.ones(64)),
            (self.route, np.full(64, 2)),
            (np.full_like(self.route, 8), self.receipt),
            (self.route.astype(float), self.receipt),
            (np.column_stack([self.route, np.zeros(128, int)]), self.receipt),
        ):
            with self.assertRaises(ValueError):
                reader.scores(self.history, self.query, route, labels)
