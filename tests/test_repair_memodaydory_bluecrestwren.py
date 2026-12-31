import unittest

import numpy as np
import rtm_repair_memodaydory_bluecrestwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 302566001
        coef = r.m.fit(first + 50000, 1)[1]
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_empty_mass(self):
        a = np.array([0.8, 0.2] + [0.0] * 8)
        v = np.stack([a, a, -a, -a])
        for tag in ("memory", "mass", "sum"):
            np.testing.assert_allclose(
                r.decode(r.encode(v, tag, None), tag), v, atol=1e-12
            )
