import unittest

import numpy as np
import rtm_repair_memodaydory_oakmosschat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 325166001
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
        self.assertEqual(z["accepted"]["n"], 8)
        for key in r.FULL:
            self.assertEqual(len(z["choices"][key]), 4)

    def test_windows(self):
        valid = [t for t in range(20) if r.certified(t)]
        self.assertTrue(np.array_equal(valid, [8, 9, 10, 11, 16, 17, 18, 19]))
        self.assertEqual(len(r.FULL), 3)
