import unittest

import rtm_repair_memodaydory_shadetern as s


class Compare(unittest.TestCase):
    def test_match(self):
        params = [0, 1]
        for k in s.ARMS:
            fn, p, m = s.assign(k, params)
            self.assertIn(m, s.d.ARMS)
            self.assertEqual(p, int(fn == s.model.scan))
        self.assertEqual(s.assign("baseline", params)[2], "raw")
        self.assertEqual(s.assign("legacy", params)[2], "memory")
