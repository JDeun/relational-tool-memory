import unittest

import numpy as np
import rtm_repair_memodaydory_clearfenlark as x


class Interpret(unittest.TestCase):
    def test_mode(self):
        p = np.arange(20).reshape(10, 2)
        flag = np.arange(10) % 2 == 0
        self.assertTrue(np.array_equal(p, x.swap(x.swap(p, flag), flag)))
        group = x.a.BITS[x.j.z.v.c.b.GROUPS]
        self.assertTrue(
            np.array_equal(x.d.e.u.LINK, group[:, :, None] == group[:, None, :])
        )

    def test_pair(self):
        seed = 280566001
        w, _ = x.f.develop(seed + 30000, 1)
        m = x.b.reader(seed + 40000, w, 1)
        bank = x.lut.catalog(w)
        v = x.compare(
            seed,
            2,
            "again",
            True,
            x.j.h.fit(seed),
            w,
            m,
            bank,
            {
                "memory": 0.0,
                "independent": "independent",
                "dependent": "dependent",
                "reset": "reset",
            },
            [1] * 24,
            (0, 0),
        )
        self.assertEqual(v["belief"]["prob"]["dependent"], [1.0] * 24)
