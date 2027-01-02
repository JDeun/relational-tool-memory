"""R5817. Price an orientation check before a batch of separate decisions."""

import unittest

import numpy as np
import rtm_failure_log_ceiling as ceiling
import rtm_failure_log_orientation as m
from test_failure_log_ceiling import HELD
from test_regex_alert_ceiling import OUTCOMES, _joint, _risks


def _cost(joint, q, w):
    total = 0.0
    for observed in (0, 1):
        aligned = np.where(OUTCOMES[:, 0] == observed, 0.75, 0.25)
        true = joint * (q * aligned + (1 - q) * (1 - aligned))
        belief = joint * (w * aligned + (1 - w) * (1 - aligned))
        belief /= belief.sum(axis=1, keepdims=True)
        estimates = _risks(belief, belief)
        action = (estimates <= estimates.min(axis=1, keepdims=True) + 1e-12).argmax(
            axis=1
        )
        total += _risks(true, belief)[np.arange(len(joint)), action].sum()
    return float(total)


class LogOrientation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        history, multiplicity, _, _ = ceiling.population()
        cls.joint = _joint(history, HELD) * multiplicity[:, None]

    def test_calibration_and_mismatched_orientation(self):
        for q, w in ((0, 1), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1, 1)):
            with self.subTest(q=q, w=w):
                expected = _cost(self.joint, q, w)
                self.assertAlmostEqual(m.risk(q, w), expected, delta=1e-12)
                self.assertAlmostEqual(m.risk(1 - q, 1 - w), expected, delta=1e-12)
        self.assertLess(m.risk(0, 0), m.risk(0, 0.5))
        self.assertLess(m.risk(0, 0.5), m.risk(0, 1))

    def test_uninformative_log_and_shared_fee(self):
        blind = _risks(self.joint, self.joint).min(axis=1).sum()
        known = _cost(self.joint, 1, 1)
        for q in (0, 0.25, 0.5, 0.75, 1):
            self.assertAlmostEqual(m.risk(q, 0.5), blind, delta=1e-12)
            no_check = _cost(self.joint, q, q)
            for n in (1, 3, 4, 16):
                paid = known + 0.04 / n
                choice, risk = m.decision(q, n)
                self.assertEqual(choice, int(paid < no_check))
                self.assertAlmostEqual(risk, min(no_check, paid), delta=1e-12)
