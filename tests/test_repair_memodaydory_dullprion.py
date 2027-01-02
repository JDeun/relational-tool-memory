import unittest

import rtm_repair_memodaydory_dullprion as d


class Ceiling(unittest.TestCase):
    def test_objectives(self):
        self.assertEqual(
            d.ceiling((1, 2), d.Q(1), False), [d.Q(3, 4), d.Q(3, 4), d.Q(1, 2)]
        )

    def test_missing(self):
        self.assertEqual(d.ceiling(None, d.Q(0), False), [d.Q(1, 2)] * 3)
