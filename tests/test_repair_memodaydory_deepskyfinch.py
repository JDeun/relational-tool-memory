import unittest

import numpy as np
import rtm_repair_memodaydory_deepskyfinch as x


class Info(unittest.TestCase):
    def test_gain(self):
        a = np.array([[[0.5, 0], [0.5, 0]], [[0.5, 0], [0.5, 0]], [[1.0, 0], [0, 0]]])
        b = a.copy()
        b[2] = a[2, ::-1]
        np.testing.assert_allclose(x.divergence(a, b, 0.5), [0, 0, np.log(2)])
        self.assertEqual(x.select((a + b) / 2, a, b, 0.5, "memory"), 2)
        self.assertEqual(x.select((a + b) / 2, a, b, 0.5, "least"), 0)

    def test_policy(self):
        s = 280966001
        w, _ = x.dist.q.f.develop(s + 30000, 1)
        model = x.dist.q.b.reader(s + 40000, w, 1)
        rate, _ = x.dist.calibration(s + 50000, 1)
        v = x.compare(
            s,
            5,
            "switch",
            True,
            x.j.h.fit(s),
            w,
            model,
            x.dist.q.lut.catalog(w),
            {
                "memory": rate,
                "greedy": rate,
                "information": rate,
                "least": rate,
                "independent": "independent",
                "dependent": "dependent",
            },
            *x.dist.timetable(s, 0, 5),
        )
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
