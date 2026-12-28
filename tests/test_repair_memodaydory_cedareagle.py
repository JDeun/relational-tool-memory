import unittest

import rtm_repair_memodaydory_cedareagle as t


class Routing(unittest.TestCase):
    def test_cold(self):
        a = list(map(t.Q, t.trial(0)["hits"]))
        self.assertEqual(max(a[1:3]), a[3])
        self.assertGreaterEqual(a[3], a[5])
