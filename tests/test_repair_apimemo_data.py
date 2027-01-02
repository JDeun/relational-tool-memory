import unittest

import numpy as np
import rtm_repair_apimemo_data as d


class Records(unittest.TestCase):
    def setUp(self):
        self.example = (
            "U",
            "V",
            ("(1,)", "1", "2"),
            ("(2,)", "4", "5"),
            ("(5,)", "8", "9"),
        )

    def test_separate(self):
        y = d.panel([self.example] * 32, [])
        np.testing.assert_array_equal(y["rows"][3], [0, 1, 1])
        self.assertEqual(y["runs"].shape, (32, 3, 3))

    def test_no_reuse(self):
        for r in (("(1,)", "8", "9"), ("(3,)", "1", "8"), ("(3,)", "3", "3")):
            with self.assertRaises(ValueError):
                d.panel([(*self.example[:-1], r)] * 32, [])

    def test_history(self):
        a = d.panel([self.example] * 32, [])
        b = d.panel([(*self.example[:-1], ("(4,)", "3", "6"))] * 32, [])
        np.testing.assert_array_equal(a["runs"][:, :2], b["runs"][:, :2])
