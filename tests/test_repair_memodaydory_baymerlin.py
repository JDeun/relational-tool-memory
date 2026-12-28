import unittest

import rtm_repair_memodaydory_baymerlin as a


class Exact(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(a.cases(), ["0", "1/4", "1/2"])
