"""R3110. Check certificates exactly for the stored floating-point coefficients."""

import json
import unittest
from fractions import Fraction

import numpy as np
import rtm_carry_online_current_increment_bounds as b


def weighted(cols, w):
    return [
        sum(k * Fraction(x) for k, x in zip(w, col, strict=True))
        for col in zip(*cols, strict=True)
    ]


def check(row):
    a, q, c = row["linear"], row["penalty"], row["target"]
    w = [Fraction(v) for v in row["weights"]]
    assert min(w) >= 0 and sum(w) > 0
    x = [Fraction(v) for v in row["fractions"]]
    assert min(x) >= 0 and max(x) <= 1
    w = [k / sum(w) for k in w]
    upper = -weighted([[v] for v in c], w)[0]
    for l, r in zip(weighted(a, w), weighted(q, w), strict=True):
        assert r >= 0
        if l > 0:
            upper += l - r if l >= 2 * r else l * l / (4 * r)
    lower = min(
        sum(
            t * (Fraction(u) - t * Fraction(v))
            for t, u, v in zip(x, ai, qi, strict=True)
        )
        - Fraction(ci)
        for ai, qi, ci in zip(a, q, c, strict=True)
    )
    assert lower <= upper
    assert (
        abs(float(lower) - row["lower"]) < 1e-14
        and abs(float(upper) - row["upper"]) < 1e-14
    )
    return (
        "impossible"
        if upper < -Fraction(b.TOL)
        else "feasible"
        if lower > Fraction(b.TOL)
        else "open"
    )


class Certificate(unittest.TestCase):
    def test_known_problem(self):
        a = np.array([[1.0], [-1.0]])
        q = np.zeros_like(a)
        for extra, label in [(-0.2, "feasible"), (0.2, "impossible"), (0.0, "open")]:
            c = np.array([0.5, -0.5]) + extra
            out = b.solve(a, q, c)
            self.assertEqual(out["status"], label)
        x = b.responses(np.array([-1.0, 1.0, 3.0, 2.0]), np.array([0.0, 0.0, 1.0, 2.0]))
        np.testing.assert_array_equal(x, [0.0, 1.0, 1.0, 0.5])

    def test_certificates(self):
        doc = json.loads(
            b.SOURCE.with_name("rtm-autoresearch-3110-bounds.json").read_text()
        )
        for group in doc["results"].values():
            for row in group.values():
                self.assertEqual(check(row), row["status"])

    def test_future(self):
        steps = np.array([[1, 4, 6, 7, 8, 10, 12, 20]])
        stop = np.zeros((1, 9), int)
        b0 = np.full((1, 9, 64), 0.4)
        corrected = np.full((1, 9, 8, 64), 0.7)
        b0[:, :, 4:] = 0.6
        first = b.groups(steps, stop, stop, stop, b0, corrected)
        self.assertEqual(first["support"][0, 0, 3], 0)
        self.assertEqual(first["support"][0, 0, 4], 19)
        b0[:, :, 6:] = 0.3
        corrected[:, :, :, 5:] = 0.0
        second = b.groups(steps, stop, stop, stop, b0, corrected)
        np.testing.assert_array_equal(
            first["support"][..., :6], second["support"][..., :6]
        )
        self.assertEqual(second["support"][0, 0, 6], 2)


if __name__ == "__main__":
    unittest.main()
