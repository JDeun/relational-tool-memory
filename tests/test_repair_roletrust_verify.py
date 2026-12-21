"""Synthetic calibration, interventions and ticket loss checks for R7011."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_roletrust_verify as audit
from test_repair_glass_verify import routes
from test_repair_transferpanel_verify import sample


def capture(seed):
    rng = np.random.default_rng(seed)
    raw = sample()
    for mode in ("shared", "blank", "route"):
        key = mode + "Logits"
        raw[key] = rng.normal(size=raw[key].shape).astype(np.float32)
    raw["transfer"] = audit.panel.fit(raw)
    return raw


def trained(raw, side):
    x = audit.src.features(raw, routes())
    y = np.where(np.repeat(side, 16) == np.arange(1024) // 8 % 2, 1, -1)
    slopes = np.zeros((7, 4))
    for k, cols in enumerate(audit.src.FEATURES):
        slopes[k, list(cols)] = audit.src.fit(x[:, cols], y)
    return slopes


class RoleTrustVerify(unittest.TestCase):
    def setUp(self):
        self.side = (np.arange(64) % 3 == 1).astype(int)
        self.grid = np.array([-0.9, 0, 0.9])
        self.raw = capture(998)
        self.coef = trained(self.raw, self.side)

    def test_features_and_gradients(self):
        x = audit.features(self.raw, routes())
        np.testing.assert_array_equal(x, audit.src.features(self.raw, routes()))
        error = audit.stationary(x, self.side, self.coef)
        self.assertLessEqual(error.max(), 1e-12)
        with self.assertRaises(ValueError):
            audit.stationary(x, 1 - self.side, self.coef)
        for c in (0, 1):
            bad = self.coef.copy()
            bad[0, c] += 1e-8
            with self.assertRaises(ValueError):
                audit.stationary(x, self.side, bad)

    def test_decoders_and_replay(self):
        raw = self.raw
        args = raw, routes(), raw["transfer"], self.coef
        choice, role = audit.decode(raw, routes(), self.grid, self.coef)
        y, r = audit.src.predict(*args, self.grid)
        np.testing.assert_array_equal(choice, y)
        np.testing.assert_allclose(role, r, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(role[16], 0)
        np.testing.assert_array_equal(role[18, 0], role[7, -1])
        self.assertTrue((role[7, 0] != role[7, -1]).any())
        replay = audit.physical(raw, routes(), self.coef)
        for a, b in zip(replay, audit.src.physical(*args), strict=True):
            np.testing.assert_array_equal(a, b)
        raw["physicalState"][1, 0, 2] *= -1
        with self.assertRaises(ValueError):
            audit.physical(raw, routes(), self.coef)

    def test_brier(self):
        order, _, _, ticket, z = np.indices(audit.glass.paired.PANEL)
        truth = np.where(order == self.side[ticket], 1, -1)
        roles = np.zeros((2, 4, 3, *truth.shape))
        roles[:, 0] = truth
        roles[:, 1] = -truth
        roles[:, 2] = np.where(z, truth, -truth)
        joint = np.full((13, 3, 2, 3), 1 / 6)
        losses = audit.brier(roles, self.side, joint)
        for i, want in enumerate((0, 1, 2 / 7, 0.25)):
            np.testing.assert_allclose(losses[:, :, :, i], want)

    def test_audit(self):
        glass = audit.glass
        training = [self.raw, capture(999)]
        captures = [capture(301), capture(302)]
        coef = np.stack([trained(raw, self.side) for raw in training])
        old = {"route": routes()}
        data = {
            "route": routes(),
            "weights": np.stack([x["transfer"] for x in captures]),
        }
        policy = audit.src.decisions(data, captures, coef, self.grid)
        joint = np.full((13, 3, 2, 3), 1 / 6)
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        score = {
            "rate": glass.live.expected(policy["choice"], latent, self.side, joint),
            "brier": audit.brier(policy["role"], self.side, joint),
        }
        self.enterContext(patch.object(glass, "requested", return_value=self.side))
        self.enterContext(patch.object(glass, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(
                audit.flip, "reference", return_value=({"grid": self.grid}, joint, {})
            )
        )

        def run():
            return audit.verify(old, training, data, count, captures, policy, score)

        self.assertEqual(run()["checked"], 13 * 3 * 2 * 21 * 64)
        for key in ("role", "physicalRole", "checks", "brier", "rate"):
            x = (score if key in score else policy)[key]
            value = x.flat[0]
            x.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            x.flat[0] = value
