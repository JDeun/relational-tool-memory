import unittest

import rtm_repair_memodaydory_ambercragfinch as r


class Active(unittest.TestCase):
    def test_names(self):
        self.assertEqual(len(set(r.RUN)), len(r.RUN))
        self.assertEqual(r.RUN[0], "memory")
        self.assertTrue(
            {"prior", "readout", "local", "nll", "smooth"}.issubset(set(r.RUN))
        )

    def test_live(self):
        seed = 299166001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _stats = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(v["scores"]["readout"][3], v["scores"]["fixed"][3])
