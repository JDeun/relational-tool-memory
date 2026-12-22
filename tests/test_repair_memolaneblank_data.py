import unittest

import numpy as np
from rtm_repair_memolaneblank_data import modify, report, source


class ExampleTest(unittest.TestCase):
    def test_unchanged_request(self):
        d = source.io.load(source.DEST, source.PINS[8023])
        y = report()[1]
        for k in d:
            if k != "right":
                np.testing.assert_array_equal(d[k], y[k])
        for a, b in zip(d["right"].flat, y["right"].flat, strict=True):
            self.assertEqual(a.split("\n", 2)[2], b.split("\n", 2)[2])
            example = b.split("\n")[1]
            self.assertNotIn("amber", example)
            self.assertNotRegex(example, r"\d")
            self.assertEqual(b.replace("<lane>", "amber").replace("<amount>", "1"), a)
            with self.assertRaises(ValueError):
                modify(b)
