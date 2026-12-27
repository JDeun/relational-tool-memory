import unittest

import rtm_repair_memodaydory_ribbonbird as r


class Equality(unittest.TestCase):
    def test_order(self):
        for mode in r.MODES:
            for task in (0, 1):
                self.assertEqual(
                    [j for i, j in r.order(mode) if i == task], list(range(128))
                )

    def test_interleave(self):
        self.assertNotEqual(r.order("alternate"), r.order("freeze"))
