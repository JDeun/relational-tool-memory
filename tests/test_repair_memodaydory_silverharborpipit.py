import unittest

import rtm_repair_memodaydory_silverharborpipit as r
from rtm_repair_memodaydory_goldsandpipit import damage, variant


class Check(unittest.TestCase):
    def test_service(self):
        first = 319166001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            damage(first, 0, variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["window"]["n"], 8)
        i = first + 80000
        y = r.run(
            i, 0, r.q.u.KINDS[0], False, coef, damage(i, 0, variant(i, 0, 0)), models
        )
        self.assertEqual(y["counts"][0], 7)

    def test_tie(self):
        self.assertEqual(
            r.choose({"a": [[2, 5], [3, 6], [3, 6]], "b": [[2, 3], [2, 4], [2, 3]]}),
            {"a": 0.25, "b": 0.0},
        )
