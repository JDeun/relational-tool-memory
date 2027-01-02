import unittest

import rtm_repair_memodaydory_shrike as s


class Shrike(unittest.TestCase):
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            s.verify({"conditions": {}})

    def test_consistency(self):
        check = {"tv": 0.0, "negative": 0}
        d = {
            "conditions": {lev: dict.fromkeys(s.MODES) for lev in s.LEVELS},
            "audit": {lev: {"coherent": check} for lev in s.LEVELS},
        }
        s.verify(d)
        check["negative"] = 1
        with self.assertRaises(ArithmeticError):
            s.verify(d)
