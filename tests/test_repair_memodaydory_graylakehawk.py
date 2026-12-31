import unittest

import rtm_repair_memodaydory_graylakehawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 321166001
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
        self.assertEqual(z["choices"]["chosen"], models["plan"].tolist())
        start = first + 80000
        a = r.run(
            start,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(start, 0, r.variant(start, 0, 0)),
            models,
            True,
        )
        self.assertEqual(a["n"], 16)

    def test_open_loop(self):
        self.assertEqual(len(set(r.FIXED)), 8)
        self.assertEqual(r.FIXED[0], (0, 0, 0))
        self.assertEqual(r.FIXED[-1], (2, 2, 2))
