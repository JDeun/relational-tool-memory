import unittest

import rtm_repair_memodaydory_sheaflark as r


class Extra(unittest.TestCase):
    def test_mixed(self):
        row = r.check(r.Q(1, 2))
        self.assertEqual(row["interaction"], r.Q(5, 48))
        self.assertEqual(row["answers"][4], 0)
