import unittest

import rtm_repair_memodaydory_freesia as f


class TestFreesia(unittest.TestCase):
    def test_exact_role(self):
        hits, oracle = f.reference((0, 0, 0), (1, 0, 0))
        self.assertEqual(hits, (0.5, 0.5, 0, 1, 0.5, 0.5))
        self.assertEqual(oracle, 31 / 32)

    def test_constant_response(self):
        hits, oracle = f.reference((0, 0, 1), (0, 0, 1))
        self.assertEqual(hits[1], 1)
        self.assertEqual(oracle, 1)

    def test_both_calls(self):
        refs = [f.reference((0, 0, 0), v) for v in [(1, 0, 0), (0, -1, 0)]]
        self.assertEqual(
            f.score("34", "00", refs), (1, 1, 0.5, 0.5, 31 / 32, 0.5, 0.5, 15 / 32)
        )
        with self.assertRaises(ValueError):
            f.score("01", "00", refs)

    def test_device_margin(self):
        values = [(0, 0, 0, 0, v) for v in (0, 1, 2)]
        alt = [(0, 0, 0, 0, 1)] * 3
        out = f.margins(values, alt, {"0": [0], "1": [1], "2": [2]})
        self.assertEqual(out["min_drop"], -0.5)
        self.assertEqual(out["losses"], [0])
