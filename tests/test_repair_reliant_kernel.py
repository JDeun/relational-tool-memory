import unittest

import numpy as np
import rtm_repair_tagbank_direct as direct
from rtm_repair_reliant_kernel import kernel


def _fixture():
    past = np.array(
        [
            (word, result)
            for slot in range(16)
            for word, result in (
                (f"wood{slot}", f"wood{slot}?!"),
                ("niño", "Ño"),
                ("빙수", "수빙"),
                (f"oak{slot}", f"?oak{slot}"),
            )
        ]
    )
    query = np.array(
        [
            (word, result)
            for i in range(32)
            for word, result in (
                (f"mint{i}", f"mint{i}?!"),
                ("한글", "글한"),
                ("apple", "APPLE"),
                ("x,🎵", "🎵,x"),
            )
        ]
    )
    route = np.repeat(np.array(list(np.ndindex(8, 2))), 8, axis=0)
    return past, query, route


def _project(gram, cross, route, signs):
    """Read a signed contrast between the two mean embeddings in kernel form."""
    projected = np.empty((4, len(route)))
    for ticket, (g, l) in enumerate(route):
        k = 2 * g + l
        labels = signs.reshape(16, 4)[k]
        positive = (labels == 1) / sum(labels == 1)
        negative = (labels == -1) / sum(labels == -1)
        d = positive - negative
        squared = d @ gram[k] @ d
        numerator = 2 * cross[ticket] @ d - (positive + negative) @ gram[k] @ d
        projected[:, ticket] = np.divide(
            numerator, squared, out=np.zeros(4), where=squared > 4e-24
        )
    return projected.clip(-1, 1)


class Similarities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.past, cls.query, cls.route = _fixture()
        cls.gram, cls.cross = kernel(cls.past, cls.query, cls.route)

    def test_reproducible_symmetric_and_positive(self):
        self.assertEqual(self.gram.shape, (16, 4, 4, 4))
        self.assertEqual(self.cross.shape, (128, 4, 4))
        self.assertEqual(self.gram.dtype, np.float64)
        self.assertEqual(self.cross.dtype, np.float64)
        gram, cross = kernel(self.past, self.query, self.route)
        np.testing.assert_array_equal(gram, self.gram)
        np.testing.assert_array_equal(cross, self.cross)
        np.testing.assert_array_equal(gram, gram.swapaxes(-1, -2))
        self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -1e-12)

    def test_true_diagonal_and_cross(self):
        past = self.past.copy()
        past[0] = ("", "")
        query = self.query.copy()
        query[:4] = past[:4]
        gram, cross = kernel(past, query, self.route)
        expected = [sum(v * v for v in d.values()) for d in direct._features("", "")]
        self.assertIn(0.0, expected)
        np.testing.assert_allclose(gram[0, :, 0, 0], expected, atol=1e-14)
        np.testing.assert_array_equal(cross[:4], gram[0].transpose(1, 0, 2))

    def test_signed_projections(self):
        for pattern in ([1, 1, -1, -1], [-1, 1, 1, -1], [0, 1, 0, -1], [-1, 0, 1, 0]):
            with self.subTest(pattern=pattern):
                signs = np.tile(pattern, 16)
                expected = direct.scores(self.past, self.query, self.route, signs)[:-1]
                got = _project(self.gram, self.cross, self.route, signs)
                np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)

    def test_permutations(self):
        rng = np.random.default_rng(240)
        order = np.array([rng.permutation(4) for _ in range(16)])
        rows = (order + 4 * np.arange(16)[:, None]).ravel()
        tickets = rng.permutation(128)
        gram, cross = kernel(self.past[rows], self.query[tickets], self.route[tickets])
        for k, p in enumerate(order):
            np.testing.assert_array_equal(gram[k], self.gram[k][:, p][:, :, p])
        for i, j in enumerate(tickets):
            g, l = self.route[j]
            np.testing.assert_array_equal(cross[i], self.cross[j][:, order[2 * g + l]])

    def test_isolation(self):
        altered = self.past.copy()
        altered[14] = ("🪁", "kite")
        gram, cross = kernel(altered, self.query, self.route)
        keep = (2 * self.route[:, 0] + self.route[:, 1]) != 3
        np.testing.assert_array_equal(
            gram[np.arange(16) != 3], self.gram[np.arange(16) != 3]
        )
        np.testing.assert_array_equal(cross[keep], self.cross[keep])
        self.assertFalse(np.array_equal(gram[3], self.gram[3]))
        self.assertFalse(np.array_equal(cross[~keep], self.cross[~keep]))

    def test_reject_extra_labels_and_bad_routes(self):
        for invalid in (
            np.column_stack([self.route, np.ones(128, int)]),
            self.route.astype(float),
            self.route - 1,
            self.route + 1,
        ):
            with self.assertRaises(ValueError):
                kernel(self.past, self.query, invalid)
        with self.assertRaises(ValueError):
            kernel(self.past[:-1], self.query, self.route)
        with self.assertRaises(ValueError):
            kernel(self.past, np.zeros((128, 2)), self.route)
