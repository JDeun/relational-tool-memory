import unittest

import rtm_repair_memodaydory_gull as g


class Gull(unittest.TestCase):
    def test_forecast(self):
        pred = {"mid": [[[0.25] * 4] + [[0.125] * 4] * 6] * 64}
        g.check(pred, {"mid": [[0]] * 64})
        with self.assertRaises(ArithmeticError):
            g.check(pred, {"mid": [[1]] * 64})

    def test_rates(self):
        with self.assertRaises(ValueError):
            g.score({"conditions": {}})
