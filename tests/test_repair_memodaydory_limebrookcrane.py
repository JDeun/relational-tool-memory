import unittest

import rtm_repair_memodaydory_limebrookcrane as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(348566001, 348566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        design = own.Deferred()
        self.assertIn("direct_self", design.eligible())
        self.assertNotIn("once", design.eligible())
        self.assertNotIn("always", design.eligible())
        info = {"t": 8, "second": {"t": 9, "actions": {"trust": 0, "off": -1}}}
        self.assertEqual(own.window(info, "trust")["t"], 9)
        self.assertEqual(own.window(info, "off")["t"], 9)
        self.assertEqual(own.window(info, "early")["t"], 8)
