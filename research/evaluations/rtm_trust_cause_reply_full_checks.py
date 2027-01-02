"""Check the balanced transmission identity and the full reconstruction."""

import unittest

import numpy as np
import rtm_trust_cause_reply_full_score as study


class FullRecovery(unittest.TestCase):
    def test_total_and_difference(self):
        x = np.zeros((4, 2, 8, 64))
        result = study.equal_mix(x, x + 1, x + 0.5, x, np.ones((3, 64)))
        self.assertTrue(result["meanEqualsOmit"])
        self.assertEqual(result["brier"], 0.5)
        self.assertEqual(result["meanBrier"], 0.25)
        self.assertEqual(result["noisePenalty"], 0.25)
        self.assertEqual(result["vsOmit"]["gain"], -0.25)

    def test_same_discounts(self):
        f = study.trial.prepare()
        self.assertEqual(study.trial.ARMS[-2:], ("no_relation", "half"))
        np.testing.assert_allclose(
            f["variance"][-1], f["variance"][-2] / 4, atol=1e-12, rtol=0
        )
