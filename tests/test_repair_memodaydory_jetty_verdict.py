"""Verify that reporting is limited to joint Boolean checks."""

import unittest

import rtm_repair_memodaydory_jetty_grade as grade
from rtm_repair_memodaydory_jetty_verdict import checks
from test_repair_memodaydory_jetty_grade import _fixture


class Verdict(unittest.TestCase):
    def test_joint(self):
        summary = grade.grade(*_fixture())
        result = checks(summary)
        self.assertTrue(all(type(v) is bool for v in result.values()))
        self.assertTrue(result["softWinsChanged"])
        self.assertTrue(result["explicitPreserved"])
        self.assertFalse(result["softWinsStable"])
        self.assertFalse(result["exactDecisionTie"])
        self.assertFalse(result["selection"])
        self.assertFalse(result["strictAccuracy"])
        summary["strictAccuracy"] = True
        with self.assertRaises(ArithmeticError):
            checks(summary)
