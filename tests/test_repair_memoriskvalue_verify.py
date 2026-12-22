"""R7752. Synthetic quartiles, risk reports and conditional decision checks."""

import unittest
from itertools import combinations, product

import numpy as np
import rtm_repair_memoriskvalue_verify as v


def _panels(seed=None):
    rng = np.random.default_rng(seed)
    panels = []
    for width in (20, 24, 36):
        shape = (2, 4, 1024, width)
        margin = (
            np.zeros(shape)
            if seed is None
            else rng.integers(-7, 8, size=shape).astype(float)
        )
        panels.append({"margins": margin, "vote": np.sign(margin).astype(np.int8)})
    return panels


def _truth():
    return np.array(
        [
            [
                1 - 2 * (a ^ b ^ fl ^ fr ^ rev)
                for _, _, fl, fr, rev in np.ndindex(64, 2, 2, 2, 2)
            ]
            for a, b in np.ndindex(2, 2)
        ]
    )


def _credit(vote, target):
    return (vote == target) + 0.5 * (vote == 0)


def _fit(first, second):
    target = _truth()[np.arange(4) ^ 2]
    bounds = np.empty((2, 3, 3))
    values = np.empty((2, 3, 4))
    for m, k in np.ndindex(2, 3):
        confidence, improvement = [], []
        for panel, col in ((first, (15, 11, 12)[k]), (second, (0, 11, 12)[k])):
            past = panel["vote"][m, :, :, col]
            after = past[np.arange(4) ^ 2]
            confidence.append(abs(panel["margins"][m, :, :, col]))
            improvement.append(_credit(after, target) - _credit(past, target))
        x, y = np.ravel(confidence), np.ravel(improvement)
        b = np.quantile(x, [0.25, 0.5, 0.75], method="midpoint")
        bounds[m, k] = b
        for j in range(4):
            subset = y[np.digitize(x, b) == j]
            values[m, k, j] = (subset.sum() + 128 * y.mean()) / (128 + len(subset))
    return bounds, values


def _oracle(first, second, test):
    bounds, values = _fit(first, second)
    pairs = [
        (g, i, j, u, w, k)
        for g, (i, j), u, w, k in product(
            range(16), combinations(range(4), 2), range(4), range(4), range(16)
        )
    ]
    g, i, j, u, w, k = np.array(pairs).T
    target = _truth()

    def record(task, world):
        row = (g * 4 + task) * 16 + k

        def lookup(key, actual):
            return test[key].transpose(1, 2, 0, 3)[actual, row][..., [0, 11, 12]]

        conf = abs(lookup("margins", world))
        predicted = np.empty_like(conf)
        for m, b in np.ndindex(2, 3):
            predicted[:, m, b] = values[m, b, np.digitize(conf[:, m, b], bounds[m, b])]
        past = lookup("vote", world)
        current = lookup("vote", world ^ 2)
        good = _credit(past, target[world, row, None, None])
        bad = _credit(past, target[world ^ 2, row, None, None])
        fixed = _credit(current, target[world ^ 2, row, None, None])

        def score(probability, checked):
            return (
                (100 - probability) * good + probability * (fixed if checked else bad)
            ) / 100

        return conf, predicted, score

    a, va, score_a = record(i, u)
    b, vb, score_b = record(j, w)
    orders = np.zeros((5, 2, 24576, 2, 3, 5), np.int8)
    groups = np.zeros((2, 5, 2, 16, 3, 5))
    for risk in range(5):
        x, y = 25 - 5 * risk, 25 + 5 * risk
        for direction, (p, q) in enumerate(((x, y), (y, x))):
            order = orders[risk, direction]
            order[..., 1] = np.sign(a - b)
            order[..., 2] = np.sign(p - q)
            order[..., 3] = np.sign(va - vb)
            order[..., 4] = np.sign(p * va - q * vb)
            for wrong, (pa, pb) in enumerate(((p, q), (q, p))):
                only_a = (score_a(pa, True) + score_b(pb, False)) / 2
                only_b = (score_a(pa, False) + score_b(pb, True)) / 2
                scores = np.where(
                    order > 0,
                    only_a[..., None],
                    np.where(
                        order < 0, only_b[..., None], ((only_a + only_b) / 2)[..., None]
                    ),
                )
                groups[wrong, risk] += (
                    scores.reshape(16, -1, 2, 3, 5).mean(1).swapaxes(0, 1) / 2
                )
    return {"orders": orders, "bounds": bounds, "values": values}, {
        "groups": groups,
        "overall": groups.mean(3),
    }


class TestRiskValueVerify(unittest.TestCase):
    def test_explicit_world_oracle(self):
        panels = _panels(7752)
        z, y = _oracle(*panels)
        result = v.verify(*panels, z, y)
        np.testing.assert_allclose(result["groups"], y["groups"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result["overall"], y["overall"], rtol=0, atol=1e-12)

    def test_midpoints_shrinkage_and_exact_boundary(self):
        first, second, test = _panels()
        signs = _truth()
        for r, col in ((first, 15), (second, 0)):
            for j, d in enumerate((1.0, 3.0, 5.0, 7.0)):
                span = slice(j * 256, (j + 1) * 256)
                oriented = signs[:, span] * (1 if j in (0, 3) else -1)
                r["margins"][0, :, span, col] = oriented * d
                r["vote"][0, :, span, col] = oriented
        test["margins"][0, :, 0, 0] = 2.0
        test["margins"][0, :, 16, 0] = np.nextafter(2.0, 0.0)
        z, _ = v.reconstruct(first, second, test)
        np.testing.assert_array_equal(z["bounds"][0, 0], [2, 4, 6])
        np.testing.assert_allclose(
            z["values"][0, 0], np.array([1, -1, -1, 1]) * 16 / 17
        )
        np.testing.assert_array_equal(z["orders"][0, 0, 0, 0, 0], [0, 1, 0, -1, -1])

    def test_reversed_information_and_empty_bins(self):
        panels = _panels()
        for r, col in zip(panels, (15, 0, 0), strict=True):
            r["vote"][..., col] = _truth()
            r["margins"][..., col] = _truth()
        z, y = v.reconstruct(*panels)
        np.testing.assert_array_equal(z["bounds"][:, 0], 1.0)
        np.testing.assert_array_equal(z["values"][:, 0], 1.0)
        np.testing.assert_array_equal(z["values"][:, 1:], 0.0)
        np.testing.assert_array_equal(y["groups"][..., 1:, :], 0.5)
        np.testing.assert_array_equal(
            y["overall"][0, 4, 0, 0], [0.875, 0.875, 0.975, 0.875, 0.975]
        )
        np.testing.assert_array_equal(
            y["overall"][1, 4, 0, 0], [0.875, 0.875, 0.775, 0.875, 0.775]
        )
        np.testing.assert_array_equal(y["overall"][0, 0], y["overall"][1, 0])

    def test_test_votes_do_not_define_orders_and_tamper_detection(self):
        panels = _panels(13)
        z, y = v.reconstruct(*panels)
        panels[-1]["vote"] *= -1
        altered, changed = v.reconstruct(*panels)
        for key in z:
            np.testing.assert_array_equal(z[key], altered[key])
        np.testing.assert_allclose(changed["groups"], 1 - y["groups"])
        with self.assertRaises(AssertionError):
            v.verify(*panels, z, y)
        z["orders"][-1, -1, -1, -1, -1, 0] = 1
        with self.assertRaises(AssertionError):
            v.verify(*panels, z, changed)
        panels[0]["margins"][0, 0, 0, 15] = np.nan
        with self.assertRaises(ValueError):
            v.fit(*panels[:2])
