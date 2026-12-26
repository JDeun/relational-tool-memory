import unittest

import rtm_repair_memoswap_data as d


class HeaderTest(unittest.TestCase):
    def test_contents(self):
        for lang in (0, 1):
            x = "('S F',)"
            lead, swap, opts = d.headers((x, "'S'", "'F'"), lang, 0, 1)
            self.assertIn("S" + x, swap)
            self.assertIn("F = 'S'", swap)
            self.assertEqual(opts[1], "'F'")
            self.assertEqual(sorted(lead), sorted(swap))

    def test_ask(self):
        self.assertEqual(d.question("x", 0, 0)[2::2], ("F", "S"))
        self.assertEqual(d.question("x", 1, 1)[2::2], ("S", "F"))
        self.assertEqual(d.ROWS.shape, (512, 6))
        self.assertEqual(d.ITEMS.tolist(), [1, 5, 9, 13, 17, 21, 25, 29])
