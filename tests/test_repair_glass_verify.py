"""Audit separate coordinates and 15 readers with synthetic captures."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_glass_verify as audit


def capture():
    _, order, d, u, z = np.unravel_index(np.arange(1024), (64, 2, 2, 2, 2))
    cue = np.column_stack([2 * u - 1, (2 * u - 1) * (2 * z - 1)])
    logits = np.column_stack([1 - order, order]).astype(float)
    raw = {
        "splitLogits": logits,
        "splitPlane": cue,
        "sharedLogits": logits[:, ::-1],
        "sharedPlane": cue * 0,
        "signalLogits": logits * 1e-14,
        "signalPlane": cue,
        "statusLogits": np.column_stack([d, 1 - d])[::4],
        "blankLogits": logits[::8] * 0,
        "routeLogits": logits[::8, ::-1],
        "ordinaryFirst": np.arange(6),
        "ordinaryLast": np.arange(6),
        "ordinaryError": np.zeros(6),
    }
    seed = np.arange(64) * 16 + np.arange(64) % 8
    pair = np.stack([seed, seed ^ 14], 1).ravel()
    rows = np.stack([pair, pair ^ 1, pair])
    raw["physicalState"] = np.column_stack([d, u, z])[rows] * 2 - 1
    raw["physicalLogits"] = logits[rows]
    raw["physicalPlane"] = cue[rows]
    return raw


def routes():
    return np.tile(
        ["A. gear\nB. coin\nRequest: gear", "A. coin\nB. gear\nRequest: gear"], (64, 1)
    )


class GlassVerify(unittest.TestCase):
    def test_geometry_and_bounds(self):
        unit = np.eye(12)[:2] * 0.05
        x = np.random.default_rng(698807).standard_normal((2, 12))
        x[:, :2] = 0
        x[0] /= np.linalg.norm(x[0])
        x[1] -= (x[1] @ x[0]) * x[0]
        x[1] /= np.linalg.norm(x[1])
        raw = {"axes": np.eye(12)[:2], "splitAxes": x}
        for mode, n in (
            ("split", 1024),
            ("shared", 1024),
            ("signal", 1024),
            ("status", 256),
            ("blank", 128),
            ("physical", None),
        ):
            shape = (n,) if n else (3, 128)
            raw[mode + "StatusChange"] = np.full(
                (*shape, 2), 0.0 if mode in ("signal", "blank") else 0.05
            )
            raw[mode + "Change"] = np.full(
                shape, 0.0 if mode in ("blank", "status") else 0.08
            )
        audit.geometry(raw, unit, 0.05)
        raw["splitAxes"] = x[::-1]
        with self.assertRaises(ValueError):
            audit.geometry(raw, unit, 0.05)
        raw["splitAxes"] = x
        raw["statusChange"][4] = 0.08
        with self.assertRaises(ValueError):
            audit.geometry(raw, unit, 0.05)

    def test_readers_and_damaged_sign(self):
        raw = capture()
        choice, role, bits = audit.decode(raw, np.array([-1.0, 0.0, 1.0]), routes())
        self.assertEqual(choice.shape, (15, 3, 2, 2, 2, 64, 2))
        np.testing.assert_array_equal(role[0, :, 0], 1)
        np.testing.assert_array_equal(role[0, :, 1], -1)
        np.testing.assert_array_equal(role[0], -role[1])
        np.testing.assert_array_equal(role[0], role[6])
        np.testing.assert_array_equal(role[[2, 4, 12]], 0)
        for mode in [7, 9, 13, 14]:
            np.testing.assert_array_equal(role[0], role[mode])
        for mode in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
            np.testing.assert_array_equal(bits[0], bits[mode])
        np.testing.assert_array_equal(bits[1], 0)
        np.testing.assert_array_equal(bits[14, ..., 0], bits[0, ..., 0])
        np.testing.assert_array_equal(bits[14, ..., 1], -bits[0, ..., 1])
        np.testing.assert_array_equal(choice[0], choice[7])
        np.testing.assert_array_equal(choice[12], bits[12, ..., 0])
        self.assertTrue(np.any(choice[9] != choice[0]))
        for k in range(3):
            np.testing.assert_array_equal(choice[13, k], choice[0, 1])
        raw["splitLogits"] = np.repeat(
            (2 * (np.arange(1024) % 2) - 1)[:, None], 2, axis=1
        )
        raw["splitLogits"][:, 1] = 0
        raw["splitLogits"][np.arange(1024) // 8 % 2 == 1] *= -1
        _, role, _ = audit.decode(raw, np.array([-1.0, 0.0, 1.0]), routes())
        np.testing.assert_array_equal(role[0, 0], -role[0, -1])
        np.testing.assert_array_equal(role[14], -role[0])
        np.testing.assert_array_equal(role[13, 0], role[0, 1])

    def test_physical_replay(self):
        raw = capture()
        choice, role, _ = audit.decode(raw, np.array([-1.0, 0.0, 1.0]), routes())
        _, _, checks, drift = audit.physical(raw, choice, role)
        np.testing.assert_array_equal(checks[:7], 0)
        self.assertGreater(checks[7], 0)
        np.testing.assert_array_equal(drift, 0)
        raw["physicalLogits"][2, :2] *= -1
        raw["ordinaryLast"][4] += 1
        _, _, checks, drift = audit.physical(raw, choice, role)
        np.testing.assert_array_equal(checks[:6], [2, 0, 0, 1, 1, 1])
        self.assertEqual(drift[2, 2], 1)
        raw["physicalState"][1, 5, 2] *= -1
        with self.assertRaises(ValueError):
            audit.physical(raw, choice, role)

    def test_target_and_receipt_accuracy(self):
        x = capture()
        grid = np.array([-1.0, 0.0, 1.0])
        y, r, b = [np.stack([a, a]) for a in audit.decode(x, grid, routes())]
        side = np.arange(64) % 2
        latent = np.zeros((2, 2, 2, 4))
        latent[:, 0, :, 0] = latent[:, 1, :, 3] = 0.5
        joint = np.full((13, 7, 2, 3), 1 / 6)
        result = audit.expected(side, latent, joint, y, r, b)
        self.assertEqual(result["rate"].shape, (13, 7, 2, 15, 64))
        np.testing.assert_allclose(result["rate"][:, :, :, 12], 1.0)
        np.testing.assert_allclose(result["target"][:, :, :, 0, ::2], 1.0)
        np.testing.assert_array_equal(result["target"][:, :, :, 0, 1::2], 0.0)
        np.testing.assert_allclose(result["target"][:, :, :, 12], 0.5)
        np.testing.assert_allclose(result["bitRate"][:, :, :, 0], 1.0)
        np.testing.assert_array_equal(result["bitRate"][:, :, :, 1], 0.0)
        np.testing.assert_array_equal(result["bitRate"][:, :, :, 14, :, 1], 0.0)

    def test_forged_roles_and_rates(self):
        raw = capture()
        grid = np.array([-1.0, 0.0, 1.0])
        y, r, b = [np.stack([a, a]) for a in audit.decode(raw, grid, routes())]
        side = np.arange(64) % 2
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        latent = audit.archive.latent(count, signs, audit.archive.activation(count))
        joint = np.full((13, 7, 2, 3), 1 / 6)
        score = audit.expected(side, latent, joint, y, r, b)
        self.enterContext(patch.object(audit, "requested", return_value=side))
        self.enterContext(patch.object(audit, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(
                audit, "control_mass", return_value=(grid, np.arange(3), joint)
            )
        )
        actual, picked, checks, _ = audit.physical(raw, y[0], r[0])
        policy = {
            "grid": grid,
            "choice": y,
            "role": r,
            "bits": b,
            "checks": np.stack([checks, checks]),
            "passed": np.ones(2, bool),
            "physicalChoice": np.stack([actual, actual]),
            "physicalRole": np.stack([picked, picked]),
        }

        def run():
            return audit.verify(
                {"route": routes()}, count, {"grid": grid}, [raw, raw], policy, score
            )

        self.assertEqual(run()["checked"], 13 * 7 * 2 * 15 * 64)
        for table, key in (
            (policy, "role"),
            (policy, "bits"),
            (policy, "physicalRole"),
            (score, "rate"),
            (score, "bitRate"),
        ):
            with self.subTest(key=key):
                old = table[key]
                table[key] = old.copy()
                table[key].flat[0] += 1
                with self.assertRaises(ValueError):
                    run()
                table[key] = old
