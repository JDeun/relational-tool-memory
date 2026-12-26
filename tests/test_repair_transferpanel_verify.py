"""Synthetic checks for fixed weights, signed transfer and shared-axis replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_transferpanel_verify as audit
from test_repair_glass_verify import capture, routes


def sample(factor=1):
    raw = capture()
    rotation = np.array([[0.0, -2.0], [4.0, 0.0]]) * factor
    raw["sharedPlane"] = raw["splitPlane"] @ rotation + 7
    raw["physicalPlane"] = raw["physicalPlane"] @ rotation + 7
    raw["physicalLogits"] = raw["physicalLogits"][..., ::-1]
    return raw


class TransferPanelVerify(unittest.TestCase):
    def test_disjoint(self):
        old = {
            "inputs": np.array(["abc"]),
            "outputs": np.array(["xyz"]),
            "route": routes(),
        }
        data = {k: np.char.add(v, "2") for k, v in old.items()}
        audit.disjoint(old, data)
        for key, value in old.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.disjoint(old, {**data, key: value})

    def test_ridge(self):
        raw = sample()
        expected = np.array([[0.0, 0.25], [-0.5, 0.0]]) / 1.01
        np.testing.assert_allclose(audit.fit(raw), expected, rtol=0, atol=1e-14)
        raw["sharedPlane"][:, 1] = 1
        with self.assertRaises(ValueError):
            audit.fit(raw)
        raw["sharedPlane"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.fit(raw)

    def test_transfer(self):
        raw = sample()
        raw["transfer"] = audit.fit(raw)
        grid = np.array([-1.0, -0.5, 0.0, 1.0])
        choice, role, bits = audit.decode(raw, grid, routes())
        np.testing.assert_array_equal(role[15], role[1])
        np.testing.assert_array_equal(bits[15], bits[8])
        np.testing.assert_array_equal(choice[15], choice[8])
        self.assertTrue(np.any(choice[1] != choice[15]))
        _, picked, checks, drift = audit.physical(raw, choice, role)
        np.testing.assert_array_equal(picked, -1)
        np.testing.assert_array_equal(checks[:6], 0)
        np.testing.assert_array_equal(drift, 0)
        # The physical reader must also use the transformed coordinates.
        raw["transfer"] = np.eye(2)
        _, _, _, drift = audit.physical(raw, choice, role)
        self.assertGreater(drift[0, 3], 0)
        # With a z-independent raw coordinate, undoing the recode flips bit two.
        raw["sharedPlane"][:, 1] = raw["splitPlane"][:, 0]
        _, _, bits = audit.decode(raw, grid, routes())
        np.testing.assert_array_equal(bits[15, 0, ..., 1], -bits[15, -1, ..., 1])

    def test_audit_and_tampering(self):
        training = [sample(), sample(-2)]
        captures = [sample(0.5), sample(-1)]
        weights = np.stack([audit.fit(raw) for raw in training])
        data = {"weights": weights.copy(), "route": routes()}
        grid = np.array([-1.0, 0.0, 1.0])
        rows = [
            {**raw, "transfer": w} for raw, w in zip(captures, weights, strict=True)
        ]
        decoded = [audit.decode(raw, grid, routes()) for raw in rows]
        choice, role, bits = [np.stack(a) for a in zip(*decoded, strict=True)]
        replay = [audit.physical(raw, choice[i], role[i]) for i, raw in enumerate(rows)]
        actual, picked, checks, _ = [np.stack(a) for a in zip(*replay, strict=True)]
        policy = {
            "grid": grid,
            "choice": choice,
            "role": role,
            "bits": bits,
            "checks": checks,
            "physicalChoice": actual,
            "physicalRole": picked,
            "passed": np.ones(2, bool),
        }
        side = np.arange(64) % 2
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        glass = audit.glass
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        joint = np.full((13, 7, 2, 3), 1 / 6)
        score = glass.expected(side, latent, joint, choice, role, bits)
        for name, result in (
            ("requested", side),
            ("path_signs", signs),
            ("control_mass", (grid, np.arange(3), joint)),
        ):
            self.enterContext(patch.object(glass, name, return_value=result))

        def run():
            return audit.verify(
                data, count, {"grid": grid}, training, captures, policy, score
            )

        result = run()
        self.assertEqual(result["checked"], 13 * 7 * 2 * 16 * 64)
        np.testing.assert_array_equal(result["drift"], 0)
        for a in (data["weights"], bits[:, 15], actual, score["bitRate"][:, :, :, 15]):
            a.flat[0] += 1
            with self.assertRaises(ValueError):
                run()
            a.flat[0] -= 1
