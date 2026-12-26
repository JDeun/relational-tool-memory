import unittest
from math import log

import rtm_repair_memodaydory_birch as b


def demo():
    data = []
    for r, x, y in b.CONDITIONS:
        for s in (-1, 1, -1, 1):
            data.append(
                [
                    r,
                    x,
                    y,
                    -x * y,
                    s,
                    r,
                    s if r == 1 else 1,
                    x,
                    r * x * y,
                    s if r == -1 else 1,
                ]
            )
    return data


class Birch(unittest.TestCase):
    def test_split(self):
        data = demo()
        data[0][-1] = 1
        a, z = b.split(data, 2)
        c = (-1, -1, -1)
        self.assertNotEqual(a[c][0], z[c][0])
        with self.assertRaises(ValueError):
            b.split(data[:-1], 2)

    def test_terms(self):
        a, _ = b.split(demo(), 2)
        d = b.associations(a)
        self.assertEqual(len(b.TERMS), 7)
        self.assertEqual((d[0]["term"], d[0]["polarity"]), ("XY", -1))
        self.assertEqual(d[5]["term"], "XYR")
        self.assertEqual(d[2]["correlations"]["R"], 1)
        self.assertIsNone(d[1]["term"])

    def test_pair(self):
        a, _ = b.split(demo(), 2)
        self.assertEqual(b.select(a, -1)["pair"], (1, 6))
        self.assertEqual(b.select(a, 1)["pair"], (1, 3))
        self.assertAlmostEqual(b.select(a, 1)["mi"], log(2))

    def test_smoothing(self):
        self.assertAlmostEqual(
            b.nll([(1, 1)], [(1, 1), (-1, -1)], (0, 1)), log(2) + log(6)
        )
        self.assertAlmostEqual(b.nll([(1, 1)], [(1, 1)], (0,)), log(4 / 3))

    def test_isolation(self):
        data = demo()
        z = b.analyze({"seed": 7, "rows": data}, 2)
        for row in data[2::4]:
            row[3:] = [1] * 7
        w = b.analyze({"seed": 7, "rows": data}, 2)
        self.assertEqual(z["discoveries"], w["discoveries"])
        self.assertEqual(z["dependence"], w["dependence"])
        self.assertNotEqual(z["loss"], w["loss"])

    def test_nats(self):
        z = b.analyze({"seed": 7, "rows": demo()}, 2)
        self.assertEqual(z["diagnostic_n"], 16)
        self.assertAlmostEqual(z["loss"]["joint"], log(132 / 3))
        self.assertAlmostEqual(z["loss"]["independent"], 5 * log(6 / 5) + 2 * log(2))
        self.assertAlmostEqual(z["loss"]["pair"], 5 * log(6 / 5) + log(8 / 3))
