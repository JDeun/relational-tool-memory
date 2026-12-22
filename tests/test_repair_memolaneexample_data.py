import unittest

import numpy as np
from rtm_repair_memolaneexample_data import modify, report, source


class ExampleTest(unittest.TestCase):
    def test_one_digit(self):
        d = source.io.load(source.DEST, source.PINS[8023])
        y = report()[1]
        for k in d:
            if k != "right":
                np.testing.assert_array_equal(d[k], y[k])
        for a, b in zip(d["right"].flat, y["right"].flat, strict=True):
            self.assertEqual(
                [(l, r) for l, r in zip(a, b, strict=True) if l != r], [("1", "2")]
            )
            with self.assertRaises(ValueError):
                modify(b)
