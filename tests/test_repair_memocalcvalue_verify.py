"""R7833. Check prospective allocations and randomization of a single probe."""

import unittest
from collections import Counter
from fractions import Fraction

import numpy as np
import rtm_repair_memocalcvalue_verify as v


def _inputs():
    panel = [
        [[(7, 7), 7, 7], [(10, 3), 10, 3], [(12, 4), 12, 4]],
        [[(6, 2), 81, 121], [(3, 5), 8, 15], [(7, 3), 111, 211]],
        [[(5, 3, 2), 13, 21], [(1, 4, 9), -5, 40], [(7, 3, 11), 10, 36]],
        [[(12, 5), 2, 3], [(10, 4), 2, 3], [(21, 8), 5, 3]],
    ]
    runs = np.array([[list(map(repr, t)) for t in row] for row in panel] * 16)
    rng = np.random.default_rng(7833)
    margin = rng.integers(-3, 4, size=(2, 64, 2, 4, 9)).astype(float)
    margin[:, ::4, 0, 0] = margin[:, ::4, 1, 0]
    return {"runs": runs}, {"margins": margin, "vote": np.sign(margin).astype(np.int8)}


def _oracle(x):
    score = np.zeros((2, 64, 10, 7, 2))
    other = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()
    for l, r in np.ndindex(2, 2):
        chosen = (x["order"][:, :, l, r] + 1) / 2
        for a, b in np.ndindex(2, 2):
            chance = np.zeros(score.shape[:-1])
            if a != b:
                chance[..., :5] = chosen if a else 1 - chosen
            else:
                chance[..., 5 + a] = 1
            first = x["vote"][:, :, l, a]
            second = x["vote"][:, other, r, b]
            pa = (first == (1 - 2 * l)) + 0.5 * (first == 0)
            pb = (second == (1 - 2 * r)) + 0.5 * (second == 0)
            score[..., 0] += chance * (pa + pb)[..., None] / 8
            score[..., 1] += chance * (pa * pb)[..., None] / 4
    return {
        "groups": score.reshape(2, 16, 4, 10, 7, 2).mean(2),
        "overall": score.mean(1),
    }


class ProbeValue(unittest.TestCase):
    def test_value_counts(self):
        a, b = Counter({1: 3, 3: 2, 5: 1}), Counter({1: 2, 3: 5, 7: 3})
        value, uncertain, margin = v._bound(a, b)
        after = sum(max(a[i], b[i]) for i in a.keys() | b.keys())
        self.assertEqual(value, Fraction(after - 10, 16))
        self.assertEqual(uncertain, Fraction(6, 16))
        self.assertEqual(margin, -0.25)
        self.assertEqual(v._bound(Counter(), Counter()), (0, Fraction(1, 2), 0))

    def test_response_cannot_change_order(self):
        d, z = _inputs()
        before = v.decisions(d, z)
        self.assertEqual(before["value"][0, 0], 0.5)
        self.assertEqual(before["value"][1, 1], 0)
        self.assertEqual(before["uncertain"][1, 1], 0.5)
        np.testing.assert_array_equal(before["vote"][:, 0, :, 1, 9], [[1, -1], [1, -1]])
        np.testing.assert_array_equal(before["order"][:, 0, :, :, :, 0], 1)
        np.testing.assert_array_equal(before["order"][:, 0, :, :, :, 2], 0)
        d["runs"][:, 1, 1:] = "99999"
        z["margins"][:, :, :, 1:] = np.nan
        after = v.decisions(d, z)
        for k in ("value", "uncertain", "order"):
            np.testing.assert_array_equal(before[k], after[k])
        np.testing.assert_array_equal(after["vote"][:, :, :, 1, 9], 0)

    def test_order_and_joint_outcomes(self):
        d, z = _inputs()
        x = v.decisions(d, z)
        y = _oracle(x)
        result = v.verify(d, z, x, y)
        np.testing.assert_array_equal(result["groups"], y["groups"])
        g = result["groups"]
        np.testing.assert_array_equal(g[..., 0, :] + g[..., 4, :], 2 * g[..., 1, :])
        np.testing.assert_array_equal(g[..., 1, 0] * 2, g[..., 5, 0] + g[..., 6, 0])
        np.testing.assert_array_equal(x["order"][..., 1], 0)
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, dict(y, overall=y["overall"] + 0.01))
        x["order"][:, :, :, :, :, 0] *= -1
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, y)

    def test_exact_comparison(self):
        values = np.full((64, 2), Fraction(1, 3))
        values[0, 0] = Fraction(2**60 + 1, 3 * 2**60)
        self.assertEqual(float(values[0, 0]), float(values[1, 0]))
        unc = np.full(values.shape, Fraction(1, 2))
        unc[0, 0] = Fraction(2, 5)
        margins = np.zeros((2, 64, 2, 10))
        margins[:, 1, 0] = 1
        order = v._orders(values, unc, margins)
        np.testing.assert_array_equal(order[0, 0, 0, 0, 0], [1, 0, -1, 1, -1])
        np.testing.assert_array_equal(order[0, 0, 1, 0, 0], [0, 0, 0, 1, 0])
