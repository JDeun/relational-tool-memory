import unittest
from collections import Counter

import rtm_repair_memodaydory_redgulltail as r


class Design(unittest.TestCase):
    def test_order(self):
        self.assertEqual(
            Counter(i for s in r.SEEDS for i in r.order(s)),
            Counter(list(range(12)) * 2),
        )
        for j in range(3):
            for cond in (0, 1):
                self.assertCountEqual(r.modes(j, cond), r.ARMS)
