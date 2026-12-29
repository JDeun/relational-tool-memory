import unittest

import rtm_repair_memodaydory_fairwoodpipit as m


class Replicate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = m.a.c.fit(186556001)

    def test_scores(self):
        for k in range(8):
            result = m.trial(186556101 + k, k, self.trained, 48)
            self.assertEqual(result["scores"]["expanded"], result["scores"]["memory"])
            self.assertEqual(sum(x[0] for x in result["groups"]["memory"]), 96)

    def test_single(self):
        m.trial(186556201, 0, self.trained, 1)
