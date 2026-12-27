"""Hand checks for the policy and coupled evidence."""

import unittest

import rtm_repair_memodaydory_greenbul as g


class GreenbulTests(unittest.TestCase):
    def setUp(self):
        self.prior = (1,) * len(g.STATES)

    def test_calibration_and_ordinary(self):
        self.assertEqual(g.STATES[0], (-1, (-1, 0, 1)))
        self.assertEqual(g.update(self.prior, 0, 1, ordinary=True)[0], 25)
        self.assertEqual(g.update(self.prior, 0, 1)[0], 7)
        self.assertEqual(g.update(self.prior, 1, 1)[0], 16)

    def test_joint_evidence_counted_once(self):
        a = {(0, 1): 1, (0, 2): -1}
        b = {(0, 1): 1, (1, 1): -1}
        weights = g.intersect(self.prior, a, b)
        self.assertEqual(weights[0], 7 * 25 * 16 * 32**3)
        self.assertIsNone(g.intersect(self.prior, a, {(0, 2): 1}))

    def test_tied_answer_and_uninformative_test(self):
        self.assertEqual(g.decide(self.prior), (1, 6))
        self.assertEqual(g.plan(self.prior, 1), (64 * 6 * 32, None))

    def test_identical_informative_choices(self):
        # In this two-state example, kinds 0 and 2 are equally informative.
        weights = tuple(int(z == (r, 0, -r)) for r, z in g.STATES)
        self.assertEqual(g.plan(weights, 1), (64 * 50 - 2 * 32, 0))
        self.assertEqual(g.decide(g.update(weights, 0, -1)), (-1, 25))
        self.assertEqual(g.decide(g.update(weights, 0, 1)), (1, 25))
