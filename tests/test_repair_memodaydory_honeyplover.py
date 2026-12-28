import unittest

import rtm_repair_memodaydory_honeyplover as r


class Degenerate(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(r.trial([r.Q(0), r.Q(1)]), [-1, 18])
