import unittest

import numpy as np
import rtm_repair_memodaygradwrite_fit as fit
import rtm_repair_memodaystrengthen_policy as policy
import rtm_repair_memodaystrengthen_score as score
import rtm_repair_memodaystrengthen_verify as verify


def fixture():
    # No stored questions, trained parameters or model traces. Use the required
    # permutation for the verifier's balanced synthetic Boolean reports.
    rng = np.random.default_rng(909701)
    labels = np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0
    tickets = np.arange(64).reshape(32, 2).repeat(2, axis=0)
    left = np.stack([tickets, tickets])
    damaged = np.arange(64) % 4 < 2
    sign = np.where(np.arange(64) % 8 < 4, 1, -1)
    clean = np.stack([sign, -sign])
    direction = np.stack([clean, np.where(damaged, -clean, clean), clean])
    right = np.empty((3, 2, 64, 2, 2), int)
    right[..., 0] = left
    right[..., 1] = np.stack((direction < 0, direction > 0), axis=-1)
    right[:, 1] = right[:, 1, :, ::-1].copy()
    plan = {"left": left, "right": right}

    meaning = np.where(labels, 1.0, -1.0)
    f = meaning * np.array([0.125, 0.25, 0.5, 0.125])
    b = np.full((64, 4), 0.625)
    obs = {
        "loc": np.zeros((2, 1024)),
        "sd": np.ones((2, 1024)),
        "slopes": np.zeros((2, 1024, 2)),
        "bias": np.array([[0.25, -0.25], [-0.5, 0.5]]),
    }
    obs["slopes"][:, 0, 0] = [1.0, -1.0]
    obs["slopes"][:, 1, 1] = [0.5, 2.0]
    states = np.zeros((64, 4, 1024))
    fb = np.stack([f, b], axis=-1)
    for lang in (0, 1):
        slope = obs["slopes"][lang, :2].diagonal()
        states[lang::2, :, :2] = (fb[lang::2] - obs["bias"][lang]) / slope
    step = np.zeros((2, 2, 1025))
    step[:, 0, 0] = [1.0, -1.0]
    step[:, 0, -1] = [0.025, -0.05]
    raw = {
        "direction": direction,
        "step": step,
        "checks": np.zeros(4),
        "latency": np.ones((2, 2, 32)),
        "base": np.full((64, 4), 0.125),
        "states": states,
        "fb": fb,
        "initial": np.ones((2, 64, 4)),
        "adapted": np.stack([-meaning, meaning]),
    }
    return obs, plan, raw, labels


class StrengthenTest(unittest.TestCase):
    def test_fixed_gain_preserves_the_baseline_term(self):
        obs, plan, raw, _ = fixture()
        f, b = raw["fb"].transpose(2, 0, 1)
        original = fit.initial(raw["fb"])
        doubled = fit.corrected(obs, raw["states"], raw["fb"], raw["step"])
        np.testing.assert_allclose(doubled - original, np.stack([-f, f]))
        np.testing.assert_allclose(doubled.mean(0), -b)
        panel = policy.replay(obs, plan, raw)
        # A linear readout plus the signed edit must exactly reproduce each
        # late branch without computing a derivative or fitting a new step.
        for j, s in enumerate((-1, 1)):
            chosen = panel["direction"] == s
            for arm, shift in ((3, doubled), (4, original)):
                expected = np.broadcast_to(raw["base"] + shift[j], (3, 2, 64, 4))
                np.testing.assert_array_equal(
                    panel["scores"][:, arm][chosen], expected[chosen]
                )
        raw["step"][0, 1, -1] = 0.125
        with self.assertRaises(AssertionError):
            policy.replay(obs, plan, raw)

    def test_pairs_bands_and_recovery(self):
        obs, plan, raw, truth = fixture()
        pol = policy.replay(obs, plan, raw)
        result = score.grade(raw, pol, truth)
        audit = verify.check(obs, plan, raw, pol, result, truth)
        self.assertTrue(audit["useful"])
        self.assertTrue(audit["improved"])
        self.assertFalse(audit["unique"])  # Signed f gets every clean pair too.
        np.testing.assert_array_equal(result["hits"][:, 0], [256, 256, 256])
        np.testing.assert_array_equal(result["hits"][:, 1], [512, 256, 512])
        np.testing.assert_array_equal(result["both"][:, 1], [256, 128, 256])
        np.testing.assert_array_equal(pol["scores"][0], pol["scores"][2])
        # Exactly 0.25 belongs to the second band.
        for band in audit["bands"]:
            np.testing.assert_array_equal(band, [[128, 0, 0, 0], [128, 128, 0, 128]])
        raw["adapted"][:, :, 0] *= -1
        pol = policy.replay(obs, plan, raw)
        result = score.grade(raw, pol, truth)
        audit = verify.check(obs, plan, raw, pol, result, truth)
        np.testing.assert_array_equal(audit["bands"][0, 0], [128, 0, 64, 128])
        self.assertEqual(result["flipped"][0, 1], 256)
        self.assertEqual(result["both"][0, 1], 192)
        self.assertEqual(audit["bothWrong"][0, 1], 64)

    def test_joint_acceptance_boundaries(self):
        obs, plan, raw, truth = fixture()
        perfect = raw["adapted"].copy()
        # Starting with the same answer for both tenants, each pair made
        # entirely right adds one hit; each pair made entirely wrong loses one.
        for good, bad, useful, improved in (
            (7, 0, False, False),
            (8, 0, True, True),
            (8, 12, True, False),
            (8, 13, False, False),
        ):
            with self.subTest(good=good, bad=bad):
                raw["adapted"] = raw["initial"].copy()
                subset = raw["adapted"][:, ::2, 0]
                subset[:, :good] = perfect[:, : 2 * good : 2, 0]
                subset[:, good : good + bad] = -perfect[
                    :, 2 * good : 2 * (good + bad) : 2, 0
                ]
                pol = policy.replay(obs, plan, raw)
                result = score.grade(raw, pol, truth)
                self.assertEqual(result["hits"][0, 1], 256 + good - bad)
                self.assertEqual(result["both"][0, 1], good)
                self.assertEqual(result["useful"], useful)
                self.assertEqual(result["improved"], improved)

    def test_rejects_timing_and_restoration_errors(self):
        obs, plan, raw, truth = fixture()
        with self.assertRaises(ValueError):
            policy.replay(obs, plan, {**raw, "latency": np.zeros(4)})
        pol = policy.replay(obs, plan, raw)
        pol["scores"][2, 1, 0, 0, 0] += 0.125
        result = score.grade(raw, pol, truth)
        self.assertFalse(result["useful"])
        np.testing.assert_array_equal(pol["pred"][0], pol["pred"][2])
        with self.assertRaises(AssertionError):
            verify.check(obs, plan, raw, pol, result, truth)
