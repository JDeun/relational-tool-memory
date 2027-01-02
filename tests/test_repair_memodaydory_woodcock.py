import unittest

import rtm_repair_memodaydory_woodcock as w


class Scalar(unittest.TestCase):
    def test_agree(self):
        x = w.Observation(0.5, -0.5, -1, -1, True)
        self.assertEqual(w.select(x, 0.5, True), 0)
        self.assertEqual(w.update(x, 0.5, 0.5, 0, None), (-1, 0.5))

    def test_likelihood(self):
        x = w.Observation(0.5, 0.5, 1, -1, True)
        self.assertAlmostEqual(
            w.update(x, 0.7, 0.5, 1, 1)[1], w.H + (1 - 2 * w.H) * 0.7
        )
        self.assertGreater(w.update(x, 0.5, 0.5, 2, 1)[1], 0.5)

    def test_none(self):
        x = w.Observation(-0.5, 0.5, 1, -1, False)
        self.assertEqual(w.select(x, 0.5, False), 0)
        self.assertEqual(w.update(x, 0.5, 0.5, 0, None)[0], -1)

    def test_cost(self):
        self.assertEqual(w.net([4, 32, 32]), 3)

    def test_forced(self):
        x = w.Observation(0.5, 0.5, 1, -1, True)
        self.assertEqual(w.select(x, 0.95, True), 2)
        self.assertEqual(w.select(x, 0.95, False), 1)
