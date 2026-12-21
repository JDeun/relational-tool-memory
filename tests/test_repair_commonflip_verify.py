"""Synthetic common reversal histories and hard-role boundary checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_commonflip_verify as audit
from test_repair_glass_verify import routes
from test_repair_transferpanel_verify import sample


def histories():
    # Asymmetric historical conditional, symmetric marginal. Live response
    # weights preserve the intended 19:1 odds and three sevenths silence.
    past = np.arange(1, 82)
    fresh = np.outer([1, 15, 19], [1, 15, 19]).ravel()
    full = np.outer(past, fresh).ravel()
    return np.stack([full, full[::-1]])[None]


class CommonFlipVerify(unittest.TestCase):
    def setUp(self):
        self.counts = histories()
        self.enterContext(
            patch.object(audit.glass.live, "worlds", return_value=self.counts)
        )

    def test_symmetry_and_posteriors(self):
        policy, joint, _ = audit.reference()
        c = np.array(audit.C, float)
        np.testing.assert_allclose(
            policy["h"], audit.src.beliefs(c), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(joint.sum(-1), 0.5)
        np.testing.assert_allclose(joint[0, 0], joint[0, 1])
        np.testing.assert_allclose(joint[-1, 0], joint[-1, 2])
        np.testing.assert_allclose(joint[-1, :, 0], joint[-1, :, 1])
        np.testing.assert_allclose(
            joint[:, 0].sum(1) @ policy["grid"] ** 2,
            (40 / 49) * (0.9 * (1 - 2 * c)) ** 2,
            atol=1e-14,
        )
        self.counts[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            audit.reference()

    def test_stopping(self):
        policy, _, metrics = audit.reference()
        c = policy["c"]
        gain = 0.81 * (1 - 2 * c) ** 2 / 7 - 0.02
        np.testing.assert_allclose(metrics["calls"], np.where(gain > 0, 40 / 7, 0))
        expected = 0.25 - (10 / 7) * np.maximum(0, gain)
        np.testing.assert_allclose(metrics["risk"], expected, rtol=0, atol=1e-14)
        self.assertAlmostEqual(metrics["cutoff"], 0.5 - np.sqrt(14) / 18)
        for table in audit.histories():
            for k in (0, 2):
                self.assertEqual(audit.optimum(table[:, k])[1], 0)

    def test_exact_ties(self):
        policy, _, _ = audit.reference()
        oracle, grid = policy["oracle"], policy["grid"]
        np.testing.assert_array_equal(oracle, audit.src.ideal(grid))
        np.testing.assert_array_equal(
            grid[(oracle == 0).any((1, 2, 3, 4))], [-0.25, 0.625]
        )
        self.assertEqual(int((oracle == 0).sum()), 8)

    def test_choice_and_score_tampering(self):
        panel = audit.panel
        captures = [sample(), sample(-1)]
        weights = np.stack([panel.fit(raw) for raw in captures])
        data = {"weights": weights, "route": routes()}
        policy, joint, score = audit.reference()
        choice = np.stack(
            [
                audit.src.prior.predict(raw, routes(), policy["grid"], w)[0][
                    list(audit.src.READERS)
                ]
                for raw, w in zip(captures, weights, strict=True)
            ]
        )
        policy["choice"] = choice
        side = np.arange(64) % 2
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        glass = audit.glass
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        score["rate"] = glass.live.expected(choice, latent, side, joint)
        self.enterContext(patch.object(glass, "requested", return_value=side))
        self.enterContext(patch.object(glass, "path_signs", return_value=signs))

        def run():
            return audit.verify(data, count, captures, policy, score)

        self.assertEqual(run()["checked"], 13 * 3 * 2 * 7 * 64)
        for field in (
            choice,
            policy["oracle"],
            policy["h"],
            score["rate"],
            score["risk"],
        ):
            saved = field.flat[0]
            field.flat[0] += 1
            with self.assertRaises(ValueError):
                run()
            field.flat[0] = saved
