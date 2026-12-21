"""Synthetic stopping, forced observations and pilot drift."""

import itertools
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_channelpilot_verify as audit
from test_repair_glass_verify import routes
from test_repair_roletrust_verify import capture, trained


class ChannelPilotVerify(unittest.TestCase):
    def setUp(self):
        inputs, outputs = np.arange(24).reshape(8, 3), np.arange(48).reshape(8, 3, 2)
        self.enterContext(
            patch.object(audit.prior.tools, "library", return_value=(inputs, outputs))
        )
        self.trace = audit.src.force(lambda i, s, n: (inputs[i, n], outputs[i, n, s]))

    def test_observations(self):
        audit.check_trace(self.trace)
        with self.assertRaises(ValueError):
            audit.check_trace(self.trace[::-1])
        law = audit.worlds()
        np.testing.assert_array_equal(law[0].sum(0), law[1].sum(0))
        self.assertFalse(np.array_equal(law[0], law[1]))
        np.testing.assert_array_equal(
            law[:, :, audit.OBS[:, 2] > 0].sum((1, 2)) * 50, 43 * audit.DEN
        )
        pi, mass = audit.pilots()
        self.assertEqual(list(mass.sum(1)), [1, 1])
        self.assertTrue(all(x > y for x, y in itertools.pairwise(pi[3:])))
        self.assertEqual(mass[0] @ np.arange(9), Fraction(28, 25))
        self.assertEqual(mass[1] @ np.arange(9), 4)

    def test_policy_boundaries(self):
        p, m, _ = audit.reference()
        y, r, a = audit.OBS.T
        for j, pi in enumerate(p["posterior"]):
            query = pi > 0.4737892368741374
            retry = pi > 5 * np.sqrt(14) / 36
            seq = p["sequence"][j]
            if not query:
                np.testing.assert_array_equal(seq, -1)
                np.testing.assert_array_equal(p["h"][j], 0)
                continue
            np.testing.assert_array_equal(seq[:, 0], 0)
            np.testing.assert_array_equal(
                seq[:, 1], np.where(y != 0, 2, 1 if retry else -1)
            )
            conditional = np.where(a > 0, (9 + 76 * pi) / 86, (4 * pi - 9) / 14)
            expected = np.where(
                y != 0, 0.9 * y * conditional, 0.72 * pi * r if retry else 0
            )
            np.testing.assert_allclose(p["h"][j], expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(m["calls"][0, :3], [0, 44 / 7, 8])
        np.testing.assert_allclose(m["risk"], m["brier"] + m["calls"] * 0.005)
        self.assertAlmostEqual(m["risk"][:, 1].mean(), 0.247656146179402)

    def test_mixture(self):
        _, prob = audit.pilots()
        live = np.arange(24).reshape(2, 12).astype(float)
        result = audit.mixture(
            {"risk": live, "rate": live[..., None, None, None]}, prob
        )
        expected = np.array(
            [[1, 1, 3 + 1.12, 3 + 4, 2, 0], [13, 13, 15 + 4, 15 + 1.12, 12, 12]]
        )
        np.testing.assert_allclose(result["mixRate"].squeeze(), expected)
        expected[:, 1:4] += 0.00125
        np.testing.assert_allclose(result["mixRisk"], expected)

    def test_tampering(self):
        readers = [capture(451), capture(208)]
        side = np.arange(64) % 2
        data = {
            "route": routes(),
            "coef": np.stack([trained(x, side) for x in readers]),
            "weights": np.stack([x["transfer"] for x in readers]),
        }
        fields, score, prob = audit.reference()
        policy = audit.src.reader.decisions(data, readers, data["coef"], fields["grid"])
        policy.update(fields, trace=self.trace)
        glass = audit.glass
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        self.enterContext(patch.object(glass, "requested", return_value=side))
        self.enterContext(patch.object(glass, "path_signs", return_value=signs))
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        score["rate"] = glass.live.expected(
            policy["choice"], latent, side, score["joint"]
        )
        score.update(audit.mixture(score, prob))

        def run():
            return audit.verify(data, count, readers, policy, score)

        self.assertEqual(run()["checked"], 2 * 12 * 2 * 21 * 64)
        for key in (
            "sequence",
            "posterior",
            "choice",
            "physicalChoice",
            "calls",
            "mixRisk",
            "mixRate",
        ):
            x = policy[key] if key in policy else score[key]
            saved = x.flat[0]
            x.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            x.flat[0] = saved
