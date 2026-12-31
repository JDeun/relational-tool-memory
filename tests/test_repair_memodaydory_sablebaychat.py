import unittest

import rtm_repair_memodaydory_sablebaychat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 320366001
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
        self.assertEqual(z["levels"][0], 1)
        self.assertEqual(len(z["levels"]), 20)

    def test_threshold(self):
        self.assertEqual([r.level(z) for z in [-0.01, 0, 0.01]], [0, 1, 2])
