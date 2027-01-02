"""Synthetic checks on tool-disjoint folds, sign uncertainty and expected hits."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_glassfit_verify as audit


def sample():
    rng = np.random.default_rng(698781)
    result = {}
    for name in audit.MODES:
        result[name + "Plane"] = rng.normal(size=(1024, 2)).astype(np.float32) * 0.002
        result[name + "Logits"] = rng.normal(size=(1024, 2)).astype(np.float32)
    for name, n in (("blank", 128), ("route", 128), ("status", 256)):
        result[name + "Logits"] = rng.normal(size=(n, 2)).astype(np.float32)
    ids = np.arange(64) % 8
    pair = np.column_stack([ids, (ids + 1) % 8])
    routes = np.tile(
        ["A. gear\nB. coin\nRequest: coin", "A. coin\nB. gear\nRequest: coin"], (64, 1)
    )
    return result, pair, routes


class GlassFitVerify(unittest.TestCase):
    def test_disjoint_and_ridge(self):
        raw, pair, _ = sample()
        mask = audit.eligible(pair)
        np.testing.assert_array_equal(mask[0, :8], [0, 0, 1, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(mask, mask.T)
        weight, pred = audit.predict(raw, mask)
        np.testing.assert_array_equal(weight[1, :, :, 2], 0)
        i = np.arange(1024)
        first = np.stack([raw[name + "Plane"] for name in audit.MODES]).astype(float)
        m = (first - first[:, i ^ 14]) / 2
        w2, x2 = audit.src.decode(np.stack([m, m]), mask)
        np.testing.assert_allclose(w2[0], weight, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(x2[0], pred, atol=1e-12, rtol=0)
        # Perturb an overlapping candidate. A held-out ticket sees the same fit.
        raw["splitPlane"][16:32] += np.arange(16)[:, None]
        changed, _ = audit.predict(raw, mask)
        np.testing.assert_array_equal(changed[:, :, 0], weight[:, :, 0])
        self.assertFalse(np.array_equal(changed[:, :, 3], weight[:, :, 3]))
        mask[0, 0] = True
        with self.assertRaises(ValueError):
            audit.predict(raw, mask)
        with self.assertRaises(ValueError):
            audit.eligible(np.tile([0, 1], (64, 1)))

    def test_four_signs(self):
        x = np.array([[0.5, -0.3], [0.0, 0.0], [1.0, -1.0], [-1.0, 1.0], [0.1, 0.9]])
        d = np.array([1, 1, 1, -1, -1])
        role = np.array([-1, 1, 1, -1, 0])
        for h in (-1.0, -0.22, 0.0, 0.89, 1.0):
            np.testing.assert_allclose(
                audit.soft(h, d, role, x),
                audit.src.soft(x, role, d, h),
                atol=1e-14,
                rtol=0,
            )

    def test_decode(self):
        raw, pair, routes = sample()
        _, pred = audit.predict(raw, audit.eligible(pair))
        grid = np.array([-1.0, -0.2, 0.0, 0.7, 1.0])
        y, est = audit.decode(raw, pred, grid, routes)
        choice, role, _ = audit.glass.decode(raw, grid, routes)
        base = {"choice": choice[None], "role": role[None], "grid": grid}
        np.testing.assert_array_equal(y, audit.src.forecast(pred[None], base)[0])
        np.testing.assert_array_equal(np.sign(est[15:18]), est[18:21])
        np.testing.assert_array_equal(np.sign(est[21:24]), est[24:27])
        self.assertLessEqual(abs(est).max(), 1.0)

    def test_brier_and_truth(self):
        _, _, pos, _, z = np.indices(audit.glass.paired.PANEL)
        u = 2 * pos - 1
        y = np.broadcast_to(u, (2, 27, 3, *u.shape))
        signs = np.stack([u, u * (2 * z - 1)], -1)
        est = np.broadcast_to(signs, (*y.shape, 2)).astype(float)
        est[:, 1] *= -1
        est[:, 2] = 0
        latent = np.zeros((2, 2, 2, 4))
        latent[:, 0, :, 0] = latent[:, 1, :, 3] = 0.5
        joint = np.full((2, 1, 2, 3), 1 / 6)
        out = audit.expected(np.arange(64) % 2, latent, joint, y, est)
        np.testing.assert_allclose(out["rate"], 1)
        for j, e in enumerate((0.0, 1.0, 0.25)):
            np.testing.assert_allclose(out["brier"][:, :, j], e)
            np.testing.assert_allclose(out["bitRate"][:, :, j], int(j == 0))

    def test_reject_bad_fields(self):
        raw, pair, routes = sample()
        mask = audit.eligible(pair)
        weight, pred = audit.predict(raw, mask)
        grid = np.array([-1.0, 0.0, 1.0])
        choice, estimate = audit.decode(raw, pred, grid, routes)
        side = np.arange(64) % 2
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        latent = audit.glass.archive.latent(
            count, signs, audit.glass.archive.activation(count)
        )
        joint = np.zeros((13, 7, 2, 3))
        joint[0, 0, :, 0] = joint[10, 0, :, 2] = 0.5
        self.enterContext(patch.object(audit.glass, "requested", return_value=side))
        self.enterContext(patch.object(audit.glass, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(
                audit.glass, "control_mass", return_value=(grid, np.arange(3), joint)
            )
        )
        policy = {
            "mask": mask,
            "weights": np.stack([weight, weight]),
            "pred": np.stack([pred, pred]),
            "choice": np.stack([choice, choice]),
            "grid": grid,
        }
        score = audit.expected(
            side,
            latent,
            joint[[0, 10], :1],
            policy["choice"],
            np.stack([estimate, estimate]),
        )

        def run():
            return audit.verify(
                {"pair": pair, "route": routes},
                count,
                {"grid": grid},
                [raw, raw],
                policy,
                score,
            )

        self.assertEqual(run()["checked"], 2 * 2 * 27 * 64)
        for table, key in (
            (policy, "mask"),
            (policy, "weights"),
            (policy, "pred"),
            (policy, "choice"),
            (score, "brier"),
            (score, "rate"),
        ):
            with self.subTest(key=key):
                old = table[key]
                table[key] = old.copy()
                table[key].flat[0] += 1
                with self.assertRaises(ValueError):
                    run()
                table[key] = old
