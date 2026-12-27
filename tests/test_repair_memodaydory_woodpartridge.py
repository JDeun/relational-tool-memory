import unittest

import rtm_repair_memodaydory_woodpartridge as m


class Independent(unittest.TestCase):
    def test_streams(self):
        self.assertEqual(len(m.SEEDS), 8)
        self.assertFalse(set(m.SEEDS) & set(m.model.SEEDS))
