"""R1677–78. Check paired timing, posterior invariants and protective criteria."""

import unittest

import numpy as np
import rtm_trust_cause_schedules_score as score


class ScheduleChecks(unittest.TestCase):
    def test_same_prefix_and_outcome_odds(self):
        ref = np.full((2, 128, 64, 4, 2), 0.125)
        cuts = np.full((2, 64), 8)
        z = ref.copy()
        z[:, 0, 8:, 0] += 0.05
        z[:, 0, 8:, 1] -= 0.05
        score.trial.verify(z, ref, cuts)
        with self.assertRaises(AssertionError):
            score.trial.verify(z, ref, cuts + 1)
        z[:, 0, 9, 1] += [0.04, -0.04]
        with self.assertRaises(AssertionError):
            score.trial.verify(z, ref, cuts)

    def test_hidden_floor_and_excess(self):
        ph = np.zeros((128, 64), int)
        ph[::2, 4:12] = 1
        ph[1::2, 4:12] = 2
        ph[:, 12:] = ph[:, 4:5] + 2
        z = np.full((128, 64, 4, 2), 0.125)
        z[:, :, 1] += 0.05
        z[:, :, 2] -= 0.05
        cuts = np.full(64, 8)
        loss, v = score.metrics(z, np.zeros_like(ph), ph, cuts)
        np.testing.assert_allclose(loss, 0.25)
        self.assertAlmostEqual(v["hidden"]["cause"], 0.29)
        self.assertEqual(v["hidden"]["n"], 512)
        self.assertEqual(v["faultSeen"]["n"], 256)
        z[0, 7, 1] += 0.01
        z[0, 7, 2] -= 0.01
        with self.assertRaises(AssertionError):
            score.metrics(z, np.zeros_like(ph), ph, cuts)

    def test_gate(self):
        vs = {"off": {"pass": True, "families": [1, 1, 1, 1]}}
        ref = {"cause": 0.25} | {k: {"tool": 0.2} for k in score.seal.score.NAMES}
        self.assertTrue(score.gate(vs, ref, ref))
        self.assertFalse(score.gate(vs, ref | {"cause": 0.26}, ref))
        self.assertFalse(
            score.gate(vs, ref | {"returnedInspection": {"tool": 0.21}}, ref)
        )
        vs["off"]["families"][0] = 0
        self.assertFalse(score.gate(vs, ref, ref))
