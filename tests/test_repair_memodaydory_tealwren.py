import unittest

import rtm_repair_memodaydory_tealwren as t


class Cost(unittest.TestCase):
    def test_bits(self):
        for mask, answer in [(0, "0"), (3, "2"), (32, "1"), (63, "6")]:
            self.assertEqual(
                t.optimize([1] * 64, [j & mask for j in range(64)])[0], answer
            )

    def test_one(self):
        self.assertEqual(
            t.optimize([1] * 64, [(j & 3) == 2 for j in range(64)])[0], "3/2"
        )
