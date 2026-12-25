"""Independent small examples only. No use of QUAY panels."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_quay_risk as r


class Risk(unittest.TestCase):
    def test_links(self):
        self.assertEqual(
            [r.actual_lane(n, F(0)) for n in range(4)],
            [F(1, 28), F(1, 4), F(3, 4), F(27, 28)],
        )
        for i in range(4):
            self.assertEqual(r.actual_lane(i, F(1, 2)), F(1, 2))
            self.assertEqual(r.actual_lane(i, F(3, 5)), r.actual_lane(3 - i, F(2, 5)))
        with self.assertRaises(ValueError):
            r.actual_lane(-1, F(1))

    def test_perfect_read(self):
        pair = (F(1, 3), F(4, 5))
        t = r.actual_lane(3, F(2, 7))
        z = r.scores(pair, t, 1, t, t, t, pair, F(1, 5), 1)
        self.assertEqual(z["floor"] + z["choice"], z["brier"])
        self.assertEqual(
            z["link"] + z["language"] + z["readChange"] + z["calibration"], 0
        )
        self.assertEqual(z["accuracy"], r.fit_accuracy(pair, F(1, 5), 1, t))

    def test_check(self):
        m = (0.5, 0.5)
        d = r.compare(m, 1, 0, 1, 1, 1, m, 0.15, 0, 0)
        self.assertAlmostEqual(d["accuracyCheckAccuracy"], 0.8)
        self.assertAlmostEqual(d["accuracy"], 0.5)
        self.assertEqual(d["accuracy"], d["atDirectAccuracy"])
        self.assertEqual(d["accuracyCheckDiff"], 1)
        self.assertEqual(d["changedCheck"], 0)

    def test_offset(self):
        row = {
            "old": [[[[0, 0, 0], [0, 1, 1]]]] * 2,
            "requests": [1] * 4 + [0] * 2,
            "links": [[0, 1]] * 3,
            "anchor": [99, 0, 1],
        }
        law = [0.3, 0.4]
        cells = [r.context(row, j, law) for j in range(56)]
        self.assertEqual(cells[:14], cells[14:28])
        self.assertEqual(cells[28:42], cells[42:])
        self.assertAlmostEqual(cells[0][1], 27 / 28)
        self.assertAlmostEqual(cells[28][1], 1 / 28)
        self.assertAlmostEqual(cells[2][1], 1 / 28)
        self.assertAlmostEqual(cells[12][1] + cells[40][1], 1)
        self.assertIn("unspecified", cells[13][-1])
