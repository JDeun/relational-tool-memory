import unittest

import rtm_repair_memodaydory_redcliffauk as r


class Partial(unittest.TestCase):
    def test_one(self):
        for k in range(8):
            for flag in (False, True):
                self.assertEqual(sum(r.partial(r.SEEDS[0], k, flag)), int(flag))

    def test_response(self):
        seed = 294366001
        coef = r.m.fit(seed + 50000, 1)[1]
        v = r.run(seed, 5, "again", True, coef, True)
        self.assertEqual(v["changes"]["discard"], 0)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertLess(v["error"], 1e-10)
