"""R7818. Enumerate copied audit histories and compare signed predictions."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memofieldrepeat_verify as v
from test_repair_memofieldaudit_verify import _audit, _inputs


def _copied(m, d, q, weights):
    # Each history consists of three actual binary change and reliability
    # pairs. Replicate each whole pair before applying the smoothed rule.
    n = sum(weights)
    total = 0
    for bits in product((0, 1), repeat=6):
        changes = hits = 0
        mass = 1
        for k, copies in enumerate(weights):
            moved, correct = bits[2 * k : 2 * k + 2]
            changes += moved * copies
            hits += correct * copies
            mass *= (d if moved else 4 - d) * (q if correct else 20 - q)
        if 8 * (hits + 1) >= 4 * (n + 2) + m * max(0, n - 2 * changes):
            total += mass
    return total / 80**3


def _rates(x):
    table = np.empty((5, 2, 5, 8))
    for m, d, j in np.ndindex(5, 2, 5):
        q = 11 + 2 * j
        table[m, d, j] = [
            _copied(m, d, q, (1, 1, 1)),
            _copied(m, d, q, (8, 3, 1)),
            1.0,
            _copied(m, d, q, (4, 4, 4)),
            _audit(12, m, d, q),
            _copied(m, d, 30 - q, (1, 1, 1)),
            _copied(m, d, 30 - q, (8, 3, 1)),
            _copied(m, d, q, (2, 1, 1)),
        ]
    key = np.minimum(4, 4 * abs(x["margins"])).astype(int)
    return table[key]


def _oracle(x):
    accept = _rates(x)
    result = np.zeros((2, 64, 2, 3, 2, 5, 8, 5))
    nxt = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()
    a, b = x["output"].T.astype(float)
    offset = ((a + b) / 2)[:, None, None, None, None]
    slope = ((a - b) / 2)[:, None, None, None, None]

    def hits(request):
        truth = (1 - 2 * request) * np.array([1.0, 0.5])[:, None]
        old = truth * x["vote"][:, :, :, request, :, None, None]
        new = np.broadcast_to(np.arange(1, 10, 2) / 10, old.shape[:-1] + (5,))

        def credit(correlation):
            version = np.broadcast_to((1 + correlation) / 2, new.shape)
            output = np.broadcast_to(
                (1 + offset * truth + slope * correlation) / 2, new.shape
            )
            return version, output

        return credit(old), credit(new)

    def score(left, right):
        a, x = left
        b, y = right
        return np.stack(((a + b) / 2, a * b, (x + y) / 2, x * y), axis=-1)

    for q, r in np.ndindex(2, 2):
        old_a, new_a = hits(q)
        old_b, new_b = [tuple(u[:, nxt] for u in pair) for pair in hits(r)]
        p = (1 + x["order"][:, :, :, q, r, :, None, None, None]) / 2
        take_a = p * accept[:, :, :, q]
        take_b = (1 - p) * accept[:, nxt][:, :, :, r]
        for chance, points in (
            (take_a, score(new_a, old_b)),
            (take_b, score(old_a, new_b)),
            (1 - take_a - take_b, score(old_a, old_b)),
        ):
            result[..., :4] += chance[..., None] * points[..., None, :] / 4
        result[..., 4] += (take_a + take_b) / 4
    groups = (
        result.reshape(2, 16, 4, 2, 3, 2, 5, 8, 5)
        .mean((2, 3))
        .transpose(0, 1, 3, 4, 2, 5, 6)
    )
    return {"accept": accept}, {
        "groups": groups,
        "overall": groups.mean(1),
        "summary": groups.mean((1, 2, 3)),
    }


class TestFieldRepeatVerify(unittest.TestCase):
    def test_explicit_64_histories_and_all_outcomes(self):
        x = _inputs()
        z, y = _oracle(x)
        result = v.verify(x, z, y)
        for k in y:
            np.testing.assert_allclose(result[k], y[k], rtol=0, atol=1e-13)

    def test_common_repetition_and_reversed_ranking(self):
        accept, y = v.reconstruct(_inputs())
        np.testing.assert_array_equal(accept[..., 0], accept[..., 3])
        np.testing.assert_array_equal(accept[..., 0:2], accept[..., ::-1, 5:7])
        np.testing.assert_allclose(
            y["groups"][..., 0, :], y["groups"][..., 3, :], atol=1e-14, rtol=0
        )
        self.assertTrue(np.any(abs(accept[..., 7] - accept[..., 0]) > 0.01))
        self.assertTrue(np.any(abs(accept[..., 4] - accept[..., 1]) > 0.01))
        np.testing.assert_array_equal(y["groups"][..., 2, 4], 1.0)

    def test_copy_counts_preserve_source_probability(self):
        dist = v._distribution((8, 3, 1), np.array([11, 19]), 20)
        np.testing.assert_array_equal(dist[[2, 5, 6, 7, 10]], 0.0)
        np.testing.assert_allclose(dist[12], [0.55**3, 0.95**3])
        np.testing.assert_allclose(dist[0], [0.45**3, 0.05**3])

    def test_altered_order_mixture_and_summary_rejected(self):
        x = _inputs()
        accept, y = v.reconstruct(x)
        z = {"accept": accept}
        with self.assertRaises(AssertionError):
            v.verify(x, z, dict(y, summary=y["summary"] + 0.01))
        accept[0, 0, 0, 0, 0, 0, 0, 2] = 0.0
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
        x["order"][1, 2, 0, 1, 1, 2] = -2
        with self.assertRaises(AssertionError):
            v.reconstruct(x)
