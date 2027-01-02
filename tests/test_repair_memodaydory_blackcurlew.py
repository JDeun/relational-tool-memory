import unittest

import rtm_repair_memodaydory_blackcurlew as t


class Notice(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(t.study(), (["5/11", "3/13", "1/3"], 54))
