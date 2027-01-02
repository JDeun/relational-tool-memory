import unittest

import numpy as np
import rtm_repair_orientfit_check as audit
from rtm_repair_reliant_audit import _compare


def _kernels(support, targets):
    gram = support @ support.swapaxes(-1, -2)
    cross = np.einsum("btcd,bcid->btci", targets, support)
    return gram, cross


def _projection(x, a, b):
    d = (a - b) / 2
    if d @ d <= 1e-12:
        return 0.0
    return np.clip((x - (a + b) / 2) @ d / (d @ d), -1, 1)


def _sign(x):
    return np.where(abs(x) <= 1e-12, 0.0, np.sign(x))


def _reference(support, targets):
    """Compute all quantities directly on non-normalized embedding coordinates."""
    batch, tickets = targets.shape[:2]
    context = np.zeros((batch, 12))
    raw = np.zeros((batch, tickets, 4))
    for b, k in np.ndindex(batch, 4):
        p0, p1, n0, n1 = support[b, k]
        aligned = np.array(
            [
                _projection(p0, p1, n1),
                -_projection(n0, p1, n1),
                _projection(p1, p0, n0),
                -_projection(n1, p0, n0),
            ]
        )
        context[b, k] = _sign(aligned).mean()
        context[b, k + 4] = aligned.mean()
        first, second = p0 - n0, p1 - n1
        if min(first @ first, second @ second) > 4e-12:
            context[b, k + 8] = (
                first @ second / (np.linalg.norm(first) * np.linalg.norm(second))
            )
        for j in range(tickets):
            raw[b, j, k] = _projection(targets[b, j, k], (p0 + p1) / 2, (n0 + n1) / 2)
    rows = [raw, _sign(raw)]
    for i in (0, 4, 8):
        rows.append(raw * context[:, None, i : i + 4])
    return context, np.concatenate(rows, axis=-1)


class OrientationFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(130)
        cls.support = rng.normal(size=(6, 4, 4, 7))
        cls.targets = rng.normal(size=(6, 9, 4, 7))
        cls.gram, cls.cross = _kernels(cls.support, cls.targets)

    def test_independent_embedding_replay(self):
        expected, requests = _reference(self.support, self.targets)
        result = audit.features(self.gram)
        query = audit.query(self.gram, self.cross)
        self.assertEqual(result.shape, (6, 12))
        self.assertEqual(query.shape, (6, 9, 20))
        np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(query, requests, atol=1e-12, rtol=0)
        for i in range(6):
            direct = _compare(self.gram[i], self.cross[i], np.array([1, 1, -1, -1]))
            np.testing.assert_allclose(query[i, :, :4], direct, atol=1e-12, rtol=0)

    def test_leading_shapes_and_channel_order(self):
        single = audit.features(self.gram[0])
        rows = audit.features(self.gram.reshape(2, 3, 4, 4, 4))
        self.assertEqual(single.shape, (12,))
        self.assertEqual(rows.shape, (2, 3, 12))
        np.testing.assert_array_equal(rows[0, 0], single)
        perm = [2, 0, 3, 1]
        before = audit.query(self.gram, self.cross).reshape(6, 9, 5, 4)
        after = audit.query(self.gram[:, perm], self.cross[:, :, perm]).reshape(
            6, 9, 5, 4
        )
        np.testing.assert_allclose(after, before[..., perm], atol=1e-12)

    def test_swaps(self):
        context = audit.features(self.gram)
        raw = audit.query(self.gram, self.cross)
        for perm, sign in (([1, 0, 3, 2], 1), ([2, 3, 0, 1], -1)):
            gram, cross = _kernels(self.support[:, :, perm], self.targets)
            np.testing.assert_allclose(audit.features(gram), context, atol=1e-12)
            np.testing.assert_allclose(audit.query(gram, cross), sign * raw, atol=1e-12)
        flipped, _ = _kernels(self.support[:, :, [2, 1, 0, 3]], self.targets)
        np.testing.assert_allclose(audit.features(flipped), -context, atol=1e-12)

    def test_degenerate_and_opposite(self):
        support = np.array(
            [[1, 1, -1, -1], [1, -1, -1, 1], [2, 1, 2, -1], [1e-6, 1e-6, -1e-6, -1e-6]],
            float,
        )[None, :, :, None]
        gram, cross = _kernels(support, np.ones((1, 1, 4, 1)))
        np.testing.assert_allclose(
            audit.features(gram), [[1, -1, 0, 0] * 3], atol=1e-12
        )
        # Opposite variants cancel when pooled despite a nonzero individual signal.
        query = audit.query(gram, cross)
        self.assertTrue(np.isfinite(query).all())
        np.testing.assert_array_equal(query[0, 0, 1::4], 0)
        np.testing.assert_array_equal(query[0, 0, 3::4], 0)

    def test_vote_threshold_and_clipping(self):
        support = np.tile([1.0, 1.0, -1.0, -1.0], (1, 4, 1))[..., None]
        values = np.array([-4.0, -1.01e-12, -1e-12, 0.0, 1e-12, 1.01e-12, 4.0])
        targets = np.broadcast_to(values[None, :, None, None], (1, 7, 4, 1))
        g, c = _kernels(support, targets)
        result = audit.query(g, c)
        np.testing.assert_array_equal(result[0, :, 0], values.clip(-1, 1))
        np.testing.assert_array_equal(result[0, :, 4], [-1, -1, 0, 0, 0, 1, 1])

    def test_bad_shapes_or_nonfinite(self):
        for g, c in (
            (self.gram[0], self.cross),
            (self.gram, self.cross[:-1]),
            (self.gram, self.cross[:, :, :3]),
            (self.gram, self.cross * np.inf),
        ):
            with self.assertRaises(ValueError):
                audit.query(g, c)
        with self.assertRaises(ValueError):
            audit.features(self.gram[..., :3])
