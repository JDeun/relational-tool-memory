import unittest

from rtm_repair_memoauditscope_verify import validate
from test_repair_memoauditscope_score import inputs, p


class Scope(unittest.TestCase):
    def test_audits(self):
        h, z = inputs()
        for s in range(2):
            row = p.assess(h, z, s)
            validate(h, z, row, s)
            row["hits"][0, 100, 0, 1] ^= 1
            with self.assertRaises(AssertionError):
                validate(h, z, row, s)
