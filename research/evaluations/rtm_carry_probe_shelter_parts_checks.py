"""R1877. Verify break-even edge cases and equal sharing of an interaction."""

import unittest

import rtm_carry_probe_shelter_parts as study


class PartsTests(unittest.TestCase):
    def test_equal(self):
        self.assertIsNone(study.crossing(0.1, 0.1))
        self.assertIsNone(study.crossing(-0.1, -0.2))
        self.assertEqual(study.crossing(0.0, 0.0), "all")
        self.assertAlmostEqual(study.crossing(0.1, -0.3), 0.25)
        self.assertAlmostEqual(study.crossing(0.0, 0.05), 0.0)
        self.assertAlmostEqual(study.crossing(0.05, 0.0), 1.0)

    def test_interaction(self):
        both = study.parts(1.0, 1.0, 1.0, 0.0)
        self.assertEqual(both, {"mass": 0.5, "conditional": 0.5, "both": 1.0})
        only = study.parts(1.0, 0.0, 1.0, 0.0)
        self.assertEqual(only, {"mass": 1.0, "conditional": 0.0, "both": 1.0})
