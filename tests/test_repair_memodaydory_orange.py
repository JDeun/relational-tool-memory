import unittest

import rtm_repair_memodaydory_orange as o


class TestOrange(unittest.TestCase):
    def test_support(self):
        d = (0, 1, 1)
        obs, h, _ = o.records(90, d)
        self.assertEqual(sorted(t[:4] for t in obs), list(o.ap.a.CONTROL))
        self.assertIn(h, o.ap.a.HYPS)
        self.assertEqual(obs, o.records(90, d)[0])
        self.assertNotEqual(obs, o.records(91, d)[0])
