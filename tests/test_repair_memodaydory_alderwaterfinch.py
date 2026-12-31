import unittest

import rtm_repair_memodaydory_alderwaterfinch as r
from rtm_repair_memodaydory_goldsandpipit import damage, q, variant


class Check(unittest.TestCase):
    def test_service(self):
        first = 319366001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            q.u.KINDS[0],
            False,
            coef,
            damage(first, 0, variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["choices"]["hold"], z["previous"]["memory"])
        i = first + 80000
        y = r.run(
            i, 0, q.u.KINDS[0], False, coef, damage(i, 0, variant(i, 0, 0)), models
        )
        self.assertEqual(
            y["window"]["scores"]["old"][3], y["window"]["scores"]["hold"][3]
        )

    def test_gain(self):
        section = {
            "scores": {"a": [0, 0, 3], "other": [0, 0, 4]},
            "diag": {"brier_a": 12, "brier_other": 17},
        }
        self.assertEqual(r.gain(section, 1, "a"), [-1, 5])
