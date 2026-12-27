import unittest

import rtm_repair_memodaydory_blackwing as b


class Dynamics(unittest.TestCase):
    def test_alternate(self):
        w = b.fit([1] + [0] * 15, (2, 2, 2))
        self.assertAlmostEqual(sum(w), 1)
        self.assertEqual(b.evaluate(w, 0)["sign"], 0.5)

    def test_perfect_model(self):
        self.assertAlmostEqual(b.evaluate([1] + [0] * 15, 0)["loss"], 0)
