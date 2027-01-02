import unittest

import rtm_repair_memodaydory_meadowbeachlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 321566001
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
        self.assertEqual(z["choices"]["memory"][0], z["choices"]["hold_memory"][0])
        self.assertEqual(z["accepted"]["n"], 8)

    def test_windows(self):
        self.assertEqual([r.certified(t) for t in r.TURNS], [False, True, False, True])
        self.assertEqual(sum(map(r.certified, range(20))), 8)
