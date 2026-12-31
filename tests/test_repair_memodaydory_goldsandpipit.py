import unittest

import rtm_repair_memodaydory_goldsandpipit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 318166001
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
        self.assertEqual(z["counts"][0], 7)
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
                7,
                False,
                False,
            )
            self.assertEqual([s[0] for s in a], [3, 7])

    def test_priority(self):
        v = [3, 0, 0, 0, 2, 1, 1, 0, 0, 1, 1]
        x = r.gridrow(8, 3, [v])
        y = r.gridrow(4, 3, [v])
        self.assertEqual(r.choose([x, y]), y)
        self.assertEqual(r.choose([x, dict(y, gain=1, turn=12)])["turn"], 12)
