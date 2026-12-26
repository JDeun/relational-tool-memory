import unittest

import rtm_repair_memodaydory_zinnia as z


class TestZinnia(unittest.TestCase):
    def test_held_out_is_not_a_wrong_guess(self):
        records = [
            {"source": [0, 0], "inside": True},
            {"source": [0.25, -0.25], "inside": False},
        ]
        check, hits, mse = z.source_score(
            records, [[0, 0], [0.5, -0.5]], {"0": [0]}, {"0": [1]}
        )
        self.assertEqual(check["eligible"], 1)
        self.assertEqual(check["accuracy"], 1)
        self.assertEqual(hits, [1, None])
        self.assertEqual(mse, [None, 0.0625])

    def test_unregistered_guess(self):
        with self.assertRaises(ValueError):
            z.source_score(
                [{"source": [0.25, 0.5], "inside": False}], [[0.25, 0.5]], {}, {}
            )

    def test_device_removal(self):
        out = z.difference([1, 1, 1, -1], [0] * 4, {"0": [0, 1], "1": [2], "2": [3]})
        self.assertEqual(out["min_drop"], 0)
        self.assertFalse(out["strict_drop"])
        self.assertEqual(out["losses"], [2])

    def test_split(self):
        self.assertEqual(
            z.split({"4": [0, 1]}, [{"inside": True}, {"inside": False}], False),
            {"4": [1]},
        )
