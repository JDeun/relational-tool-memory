import unittest

import rtm_repair_memodaydory_bluecuckoo as c


class Polarity(unittest.TestCase):
    def test_reference(self):
        t = next(c.rates())
        self.assertGreater(t["reference"][1], 64)
        self.assertLess(t["fixed"][0], c.Q(19, 20))
        self.assertLess(t["local"][0], t["fixed"][0])
