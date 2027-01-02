"""Synthetic reference traces, conditional rules and replay checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_directionref_verify as audit
from test_repair_glass_verify import routes
from test_repair_roletrust_verify import capture, trained


class DirectionReferenceVerify(unittest.TestCase):
    def setUp(self):
        inputs = np.arange(24).reshape(8, 3)
        outputs = np.arange(48).reshape(8, 3, 2)
        self.enterContext(
            patch.object(audit.prior.tools, "library", return_value=(inputs, outputs))
        )
        self.trace = audit.src.reference(
            lambda i, bit, stage: (inputs[i, stage], outputs[i, stage, bit])
        )

    def test_marker_trace(self):
        audit.check_trace(self.trace)
        with self.assertRaises(ValueError):
            audit.check_trace(self.trace[:, ::-1])
        self.trace[3, 1, 3] += 1
        with self.assertRaises(ValueError):
            audit.check_trace(self.trace)

    def test_forecasts(self):
        fields, result = audit.reference()
        baseline = audit.src.beliefs(audit.src.OBS, audit.src.C)
        np.testing.assert_allclose(fields["h"], baseline, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(fields["grid"], np.unique(baseline))
        h = fields["h"].reshape(3, 6, 3, 3, 2)
        # The reference must be insensitive to r, all other readers to a.
        np.testing.assert_array_equal(np.diff(h[:, 0], axis=2), 0)
        np.testing.assert_array_equal(np.diff(h[:, 1:], axis=-1), 0)
        np.testing.assert_array_equal(h[2, 2:4], 0)
        np.testing.assert_allclose(result["joint"].sum(-1), 0.5)
        np.testing.assert_allclose(
            result["risk"], result["brier"] + 0.005 * fields["calls"]
        )

    def test_shared_marker_analytic(self):
        fields, result = audit.reference()
        # The live/reference product retains the direction exactly when
        # independent errors cancel and the unshared episode flip is absent.
        reliability = 1 - 2 * fields["c"][:, None] * (1 - fields["rho"])
        hit = 0.5 + 2 / 7 * 0.81 * reliability
        loss = 0.25 + (0.81**2 / 7) * (1 - 2 * reliability)
        np.testing.assert_allclose(result["pathRate"][:, :, 0], hit)
        np.testing.assert_allclose(result["brier"][:, :, 0], loss)
        np.testing.assert_allclose(result["brier"][:, :, 4], 0.25)
        np.testing.assert_allclose(result["pathRate"][2, :, 1:], 0.5)
        np.testing.assert_array_equal(np.diff(result["joint"][:, :, 1:], axis=1), 0)
        np.testing.assert_allclose(result["pathRate"][0, :, 1], 0.5 + 18 / 49)

    def test_decisions_and_tampering(self):
        readers = [capture(12), capture(88)]
        side = np.arange(64) % 2
        data = {
            "route": routes(),
            "coef": np.stack([trained(raw, side) for raw in readers]),
            "weights": np.stack([x["transfer"] for x in readers]),
        }
        fields, score = audit.reference()
        policy = audit.src.reader.decisions(data, readers, data["coef"], fields["grid"])
        policy.update(fields, trace=self.trace, obs=audit.OBS.copy())
        glass = audit.glass
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        self.enterContext(patch.object(glass, "requested", return_value=side))
        self.enterContext(patch.object(glass, "path_signs", return_value=signs))
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        score["rate"] = np.stack(
            [
                glass.live.expected(policy["choice"], latent, side, row)
                for row in score["joint"]
            ]
        )

        def run():
            return audit.verify(data, count, readers, policy, score)

        self.assertEqual(run()["checked"], 3 * 5 * 6 * 2 * 21 * 64)
        for key in ("h", "choice", "physicalRole", "joint", "pathRate", "rate"):
            x = policy[key] if key in policy else score[key]
            saved = x.flat[0]
            x.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            x.flat[0] = saved
