import unittest

import numpy as np
import rtm_repair_echo_data as src
import rtm_repair_echo_law as law
import rtm_repair_echo_policy as policy
import rtm_repair_echo_score as score
import rtm_repair_echo_tools as tools
import rtm_repair_slotrepeat_data as old


class Echo(unittest.TestCase):
    def test_orientation_uses_only_corresponding_display(self):
        p = np.zeros((2, 5, 2, 64, 2))
        p[:, :, 0, 0] = [0.31, 0.91]
        q = policy.weaker(p)
        np.testing.assert_allclose(q[0, 0, 0, :, :, 0], [[0.69, 0.09], [0.91, 0.31]])
        self.assertTrue((q[:, :, 1, 0] == 1).all())
        self.assertTrue((q[:, :, 1, 1] == 0).all())
        p[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            policy.weaker(p)

    def test_exact_nonidentifiability_and_selective_signal(self):
        n = law.latent()
        np.testing.assert_array_equal(n.sum((1, 3)), [[840, 360, 360, 840]] * 2)
        x = tools.fixtures()
        data = old.io.load(old.DEST, old.PINS[6919])
        mass, first, mu = law.channels(n, src.decode(x, data))
        np.testing.assert_allclose(mass[:, 2, 0], [0, 4 / 7])
        np.testing.assert_allclose(mass[:, 3, 0], [1, 1])
        np.testing.assert_allclose(mu, [[0.5, 0.5], [0.8, -5 / 6]])
        self.assertTrue(np.allclose(mass[:, 6:8], mass[:, 8:]))
        self.assertFalse(np.allclose(first[:, 6:8], first[:, 8:]))
        x["observed"][0, 0, 0, 2] = x["isolated"][0, 0, 1, 0]
        with self.assertRaises(AssertionError):
            src.decode(x, data)

    def test_eight_conflicts_prefer_prior_evidence_for_weak(self):
        mass, first, mu = law.channels(
            law.latent(),
            np.array([[[1] * 4, [-1] * 4], [[-1] * 4, [0] * 4], [[-1] * 4, [0] * 4]]),
        )
        q = policy.plan({"mass": mass, "first": first, "mu": mu}, np.array([1.0, 0.0]))
        self.assertEqual(q["which"][0, 0, 0, 0], 9)
        self.assertEqual(q["which"][0, 1, 0, 0], 2)
        self.assertTrue((q["which"][:, :, :, 0] > 0).all())
        self.assertTrue((q["which"][:, :, 1, 1] == 0).all())
        np.testing.assert_allclose(
            q["value"][2, 1, :, 2] - q["value"][2, 1, :, 0],
            q["value"][0, 0, :, 2] - q["value"][0, 0, :, 0],
            atol=1e-13,
        )

    def test_strong_controls_dominate_weak_candidate(self):
        fixed = np.full((4, 2, 2, 5, 2, 2, 2, 64, 10), 0.6)
        adaptive = fixed[..., :2].copy()
        adaptive[0, 1, :, 0, ..., 0] = 0.62
        pair = np.stack([np.arange(64) % 8, (np.arange(64) + 1) % 8], axis=1)
        self.assertTrue(score.summary(fixed, adaptive, pair)["unique"].all())
        fixed[0, 1, :, 2, ..., 7] = 0.625
        self.assertFalse(score.summary(fixed, adaptive, pair)["unique"].any())
