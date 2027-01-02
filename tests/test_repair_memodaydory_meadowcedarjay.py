import unittest

import rtm_repair_memodaydory_meadowcedarjay as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 318366001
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
        self.assertEqual(z["now"]["scores"]["other"][3], 1)
        for j in (70000, 80000):
            a = r.run(
                first + j,
                0,
                r.q.u.KINDS[0],
                False,
                coef,
                r.damage(first + j, 0, r.variant(first + j, 0, 0)),
                models,
                4,
                3,
            )
            self.assertEqual(a["counts"][10], 1)

    def test_search(self):
        v = {"h": 3, "turn": 8, "counts": [6, 1, 1, 1, 1], "gain": 1}
        alt = dict(v, turn=12, counts=[6, 1, 1, 1, 2])
        self.assertEqual(r.choose([v, alt]), alt)
