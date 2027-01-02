import unittest

from rtm_kv_ceiling import bounds, detail


class UpperBounds(unittest.TestCase):
    def test_not_a_direct_oracle(self):
        self.assertEqual(
            bounds({"direct": [1, 1], "full": [1, 0], "prefix": [0, 1]}, [1, 1]),
            {"joint": 0, "mix": 1, "same": 0},
        )
        self.assertEqual(
            bounds({"full": [1, 1], "old": [1, 1]}, [1, 1]),
            {"joint": 1, "mix": 1, "same": 1},
        )
        with self.assertRaises(ValueError):
            bounds({"direct": [1, 1]}, [1, 1])

    def test_margins(self):
        row = {
            "predictions": {"full": [1, 0], "old": [1, 1]},
            "edit": True,
            "margins": {"full": [0.5, -2.0, -0.1], "old": [1.5, -2.0, 1.9]},
        }
        summary = detail([row, {**row, "edit": False}], [[0, 0], [1, 1]])
        self.assertEqual(summary["limits"]["joint"], 1)
        self.assertEqual(summary["choices"], {"10": 2})
        self.assertEqual(summary["margins"]["old"], {"mean": 1.0, "max": 2.0, "n": 3})
