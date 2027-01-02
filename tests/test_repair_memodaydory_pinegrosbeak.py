import unittest

import rtm_repair_memodaydory_pinegrosbeak as p


class Packing(unittest.TestCase):
    def test_six(self):
        q = [0.0] * 17
        q[6] = 1.0
        self.assertEqual(p.row(q, 2, 4)["mean"], 1 + 6 * 9 / 8 + 4)
        self.assertEqual(p.row(q, 2, 0)["p95"], 19)
