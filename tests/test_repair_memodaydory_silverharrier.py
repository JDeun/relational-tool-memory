import unittest

import rtm_repair_memodaydory_silverharrier as t


class Support(unittest.TestCase):
    def test_values(self):
        self.assertEqual(t.evaluate(t.Q(0))["interval"], ["3/20", "9/10"])
        self.assertEqual(t.evaluate(t.Q(1, 2))["match"], "2/5")
