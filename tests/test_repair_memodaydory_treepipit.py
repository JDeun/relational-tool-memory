import unittest

import rtm_repair_memodaydory_treepipit as t


class Code(unittest.TestCase):
    def test_correction(self):
        c = t.codes((0, 0, 0, 0), 3)
        self.assertLessEqual(c["action"]["all"], c["posterior"]["all"])
