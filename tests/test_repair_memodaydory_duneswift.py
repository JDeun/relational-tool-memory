import unittest

import rtm_repair_memodaydory_duneswift as d


class Walk(unittest.TestCase):
    def test_path(self):
        self.assertEqual(d.walk(d.Q(0)), (1, 2))
        self.assertEqual(d.walk(d.Q(1)), (0, 4))
        self.assertEqual(d.walk(d.Q(1, 2), 2), (d.Q(1, 4), 2))
        law = [(d.Q(1), d.Q(2)), (d.Q(0), d.Q(4))]
        self.assertEqual(d.panel(law, 1, True), (0, 66))
