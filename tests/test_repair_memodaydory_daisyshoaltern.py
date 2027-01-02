import unittest

import rtm_repair_memodaydory_daisyshoaltern as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(346366001, 346366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        record = {"menus": [[0.1, 0.4], [0.2, 0.4], [0.2, 0.3]]}
        self.assertEqual(own.pick(record, [0, 1]), 1)
        self.assertEqual(own.pick(record, [1]), 0)
        self.assertEqual(own.pick(record, [1, 0]), 1)
        record["menus"][2] = [0.4, 0.2]
        self.assertEqual(own.pick(record, [0, 1]), 2)
        self.assertEqual(own.pick(record, [1, 0]), 1)
