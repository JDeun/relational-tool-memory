import unittest

import numpy as np
import rtm_repair_memodaydory_frostwoodauk as r


class Reopen(unittest.TestCase):
    def test_limit(self):
        self.assertAlmostEqual(r.loss([(0.2, 0.8), (0.8, 0.2)], 0.5), 2 * np.log(2))
        self.assertGreater(r.loss([(0.2, 0.8), (0.8, 0.2)], 0.0), 2 * np.log(2))

    def test_actual(self):
        seed = 280766001
        w, _ = r.q.f.develop(seed + 30000, 1)
        m = r.q.b.reader(seed + 40000, w, 1)
        rate, scores = r.calibration(seed + 50000, 1)
        self.assertEqual(rate, r.RATES[int(scores.argmin())])
        bank = r.q.lut.catalog(w)
        a = r.q.compare(
            seed,
            1,
            "switch",
            True,
            r.q.j.h.fit(seed),
            w,
            m,
            bank,
            {
                "memory": rate,
                "static": 0.0,
                "balanced": 0.5,
                "independent": "independent",
                "dependent": "dependent",
            },
            *r.timetable(seed, 0, 1),
        )
        self.assertEqual(a["scores"]["memory"], a["scores"]["direct"])
