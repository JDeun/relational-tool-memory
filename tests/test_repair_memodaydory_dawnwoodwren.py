import unittest

import numpy as np
import rtm_repair_memodaydory_dawnwoodwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 323166001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["first"]["n"], 4)
        self.assertEqual(z["accepted"]["n"], 8)

    def test_certification(self):
        self.assertTrue(
            np.array_equal(
                np.flatnonzero([r.certified(t) for t in range(20)]),
                [8, 9, 10, 11, 16, 17, 18, 19],
            )
        )
        arc = [(0, 0, 0), (1, 1, 1)]
        self.assertEqual(r.source(r.source(arc, [1, 0]), [1, 0]), arc)
