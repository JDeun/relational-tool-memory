"""R2744. Exhaustive checks and validation of every pre-outcome bound."""

import itertools
import json
import unittest

import numpy as np
import rtm_carry_online_current_boundary_limits as bounds


class SharedTarget(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(274401)
        for _ in range(12):
            p, q = rng.random((2, 2, 3, 3))
            w = rng.dirichlet(np.ones(3))
            result = bounds.limits(p, q, w)
            values = []
            for bits in itertools.product((0, 1), repeat=6):
                target = np.array(bits).reshape(2, 1, 3)
                gain = (q - target) ** 2 - (p - target) ** 2
                values.append(np.average(gain, axis=1, weights=w).mean())
            self.assertAlmostEqual(result["low"], min(values))
            self.assertAlmostEqual(result["high"], max(values))
            self.assertAlmostEqual(result["width"], max(map(abs, values)))

    def test_paths_cannot_choose_separate_labels(self):
        p = np.array([[[0.0], [1.0]]])
        result = bounds.limits(p, 1 - p, np.array([0.5, 0.5]))
        self.assertEqual(result["width"], 0)
        self.assertEqual(result["shift"], 1)
        self.assertEqual(result["marginal"], 0)

    def test_identical(self):
        p = np.ones((1, 1, 1))
        self.assertFalse(any(bounds.limits(p, p, np.ones(1)).values()))


def compare():
    doc = json.loads(bounds.PATH.read_text())
    assert doc == bounds.report()
    path = bounds.PATH.with_name("rtm-autoresearch-2739-boundary.json")
    scores = json.loads(path.read_text())
    n = 0
    for key, row in doc["rows"].items():
        env, schedule = key.split("/")
        r = scores["rows"][env][schedule]["brier"]
        for name, data in row.items():
            comparisons = (
                (("full", "none", data),)
                if name == "reference"
                else [(name, k, v) for k, v in data.items() if k != "ratio"]
            )
            for p, q, v in comparisons:
                measured = r[q] - r[p]
                assert v["low"] - 1e-13 <= measured <= v["high"] + 1e-13
                assert abs(measured) <= v["width"] + 1e-13
                n += 1
    assert n == 84
    return n


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--compare"]:
        print(compare())
    else:
        unittest.main()
