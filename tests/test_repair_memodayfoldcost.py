"""Check folded reader scheduling, correctness and storage with synthetic clocks."""

import unittest

import numpy as np
import rtm_repair_memodayfoldcost_measure as d
from rtm_repair_memodayfoldcost_score import grade
from rtm_repair_memodayfoldcost_verify import check


def fixture():
    order, arms = d.schedule()
    ticks = np.empty((32, 7, 7, 2, 2), np.int64)
    t = 123456789
    for i in order:
        for j in range(7):
            for a in arms[i, j]:
                delta = 100_000 * (2 - a % 2)
                ticks[i, a, j] = [[t, t + delta], [t, t + delta]]
                t += delta + 1
    return {
        "ticks": ticks,
        "order": order,
        "arms": arms,
        "scores": np.ones((3, 7, 2, 64, 4)),
        "measured": np.ones((32, 7, 7, 8)),
        "cache": np.array([2**21] * 6 + [2**20]),
        "retained": np.array([16400, 73744] * 3 + [16400]),
        "prep": np.ones(7, int),
    }, {"scores": np.ones((3, 9, 2, 64, 4))}


class FoldTest(unittest.TestCase):
    def test_matched(self):
        r, p = fixture()
        s = grade(r, p)
        self.assertTrue(check(r, p, s)["passed"].all())
        np.testing.assert_allclose(s["p95"][:2, 0], [0.2, 0.1])
        np.testing.assert_allclose(s["ci"], 2)

    def test_errors_and_restoration(self):
        r, p = fixture()
        r["measured"][3, 1, 4, 7] = -1
        r["scores"][2, 3, 1, 3, 1] += 1e-8
        r["scores"][1, 4, 0, 3, 3] += 0.0002
        s = grade(r, p)
        self.assertFalse(check(r, p, s)["passed"].any())
        self.assertEqual(s["mismatch"][1], 1)
        self.assertFalse(s["restored"][3])
        self.assertGreater(s["maxError"][4], 1e-4)

    def test_swapped_measurements(self):
        r, p = fixture()
        s = grade(r, p)
        r["ticks"][0, 0, 0] = r["ticks"][0, 1, 0]
        with self.assertRaises(ValueError):
            check(r, p, s)
