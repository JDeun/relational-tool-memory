"""Verify identical eligibility and separate secondary family on synthetic cases."""

import unittest

import numpy as np
import rtm_carry_online_current_confirmed_attenuation_score as score

aux = score.frozen


class Secondary(unittest.TestCase):
    def test_rates(self):
        rates = aux.rates()
        np.testing.assert_array_equal(rates[0], 0.11)
        np.testing.assert_allclose(
            rates[1], [0.14022989, 0.11335398, 0.12159442], rtol=0, atol=1e-7
        )
        b = np.ones((1, 1, 2))
        p = np.zeros((3, 1, 1, 2))
        v = aux.adjust(p, b, np.array([[[True, False]]]), rates)
        np.testing.assert_array_equal(v[:, 0, 0, 0], rates.ravel())
        np.testing.assert_array_equal(v[:, 0, 0, 1], 0.0)

    def test_secondary(self):
        self.assertEqual(len(score.NAMES), 9)
        self.assertEqual(len(score.trial.NAMES), 12)
        self.assertEqual(
            score.controls("common"),
            ("common-direct", "common-off", "0.8B", "full", "none"),
        )
        tests = []
        rows = {}
        for i, env in enumerate(("usual", "shifted")):
            y = np.zeros((128, 64))
            phase = np.broadcast_to(np.arange(64) % 5, y.shape)
            matched = np.arange(128) % 2 == 0
            x = np.random.default_rng(291200 + i).uniform(0.5, 0.6, (2, 9, 128, 9, 64))
            x[:, 0] *= 0.1
            x[:, 3] *= 0.2
            rows[env], effects = score.evaluate(
                {"forecast": x},
                slice(None),
                y,
                phase,
                matched,
                ~matched,
                score.seal.SEEDS[i],
            )
            tests.extend(effects)
        decision, main = score.decide(tests, rows)
        self.assertEqual(len(main["contrasts"]), 80)
        self.assertTrue(all(v["secondaryPass"] for v in decision.values()))
        rows["usual"]["fourth"]["candidates"]["common"]["protect"]["novel"][
            "mean"
        ] = -0.01
        self.assertFalse(score.decide(tests, rows)[0]["common"]["secondaryPass"])


if __name__ == "__main__":
    unittest.main()
