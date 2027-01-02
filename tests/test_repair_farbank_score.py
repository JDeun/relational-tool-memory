import unittest
from unittest.mock import patch

import rtm_repair_farbank_score as s


class SameCriteria(unittest.TestCase):
    def test_changed(self):
        with patch.dict(s.PINS, {7120: "other"}), self.assertRaises(ValueError):
            s.report()

    def test_rules(self):
        self.assertEqual(s.p.METHODS, s.original.p.METHODS)
        self.assertEqual(s.p.DAMAGED, s.original.p.DAMAGED)
