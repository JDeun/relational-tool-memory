"""Synthetic sign isolation, contrast indexing and tamper detection."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_glasspair_verify as audit


def sample():
    # Add an order offset larger than either true signed coordinate.
    _, order, d, pos, z = np.unravel_index(np.arange(1024), audit.SHAPE[:-1])
    u = 2 * pos - 1
    cue = np.column_stack([u, u * (2 * z - 1)])
    offset = (1 - 2 * order)[:, None] * np.array([2, 4])
    # A polarity-dependent logit term changes the original role vote.
    delta = (1 - 2 * order) + 2 * u
    logits = np.column_stack([delta, np.zeros_like(delta)])
    direct = np.column_stack([1 - order, order])
    raw = {
        "splitLogits": logits,
        "splitPlane": cue + offset,
        "sharedLogits": -logits,
        "sharedPlane": cue,
        "signalLogits": logits * 0,
        "signalPlane": offset,
        "blankLogits": direct[::8],
        "routeLogits": -direct[::8],
        "statusLogits": (direct * np.where(d[:, None] == 1, 2, -1))[::4],
    }
    return raw, cue, offset


def routes():
    return np.tile(
        ["A. gear\nB. coin\nRequest: gear", "A. coin\nB. gear\nRequest: gear"], (64, 1)
    )


class GlassPairVerify(unittest.TestCase):
    def test_odd_even_identity(self):
        raw, cue, offset = sample()
        parts, single = audit.components(raw["splitPlane"].reshape(audit.SHAPE))
        np.testing.assert_array_equal(parts, np.stack([cue + offset, cue, offset]))
        np.testing.assert_array_equal(single.reshape(1024, 2), cue)
        stacked = np.tile(parts, (2, 3, 1, 1, 1))
        out = audit.diagnostic(stacked)
        np.testing.assert_array_equal(out["rescued"], 512)
        np.testing.assert_array_equal(out["errors"][:, :, 1], 0)
        np.testing.assert_array_equal(
            out["amplitude"][:, :, :, 1], np.tile([4, 1, 4], (2, 3, 1))
        )
        with self.assertRaises(ValueError):
            audit.components(raw["splitPlane"])

    def test_new_orders_and_controls(self):
        raw, _, _ = sample()
        grid = np.array([-1.0, 0.0, 0.5, 1.0])
        choice, role, bits, _ = audit.decode(raw, grid, routes())
        self.assertEqual(choice.shape, (31, 4, 2, 2, 2, 64, 2))
        np.testing.assert_array_equal(bits[15], bits[21])
        np.testing.assert_array_equal(bits[15], bits[18])
        np.testing.assert_array_equal(bits[15], bits[24])
        np.testing.assert_array_equal(bits[17], 0)
        np.testing.assert_array_equal(role[15, :, 0], 1)
        np.testing.assert_array_equal(role[15, :, 1], -1)
        np.testing.assert_array_equal(role[15], role[21])
        np.testing.assert_array_equal(role[15], -role[16])
        np.testing.assert_array_equal(role[18:21], role[:3])
        np.testing.assert_array_equal(role[27:29], 0)
        np.testing.assert_array_equal(role[29], role[15])
        np.testing.assert_array_equal(role[30], role[15])
        self.assertTrue(np.any(role[15] != role[18]))
        self.assertTrue(np.any(choice[29] != choice[30]))

    def test_random_coordinate_vs_flat_reader(self):
        raw, _, _ = sample()
        rng = np.random.default_rng(953)
        for key, v in raw.items():
            raw[key] = rng.normal(size=v.shape).astype(np.float32)
        grid = np.array([-1.0, -0.62, 0.0, 0.22, 1.0])
        y, r, b, parts = audit.decode(raw, grid, routes())
        other = audit.src.extra(raw, grid)
        for got, want in zip((y[15:], r[15:], b[15:], parts), other, strict=True):
            np.testing.assert_array_equal(got, want)

    def test_forged_component_or_summary(self):
        raw, _, _ = sample()
        grid = np.array([-1.0, 0.0, 1.0])
        raw_routes = routes()
        choice, role, bits, parts = [
            np.stack([x, x]) for x in audit.decode(raw, grid, raw_routes)
        ]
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
        score = audit.glass.paired.expected(
            side, latent, joint[[0, 10], 0], choice, role, bits
        )
        score.update(audit.diagnostic(parts))
        self.enterContext(patch.object(audit.glass, "requested", return_value=side))
        self.enterContext(patch.object(audit.glass, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(
                audit.glass, "control_mass", return_value=(grid, np.arange(3), joint)
            )
        )
        policy = {
            "grid": grid,
            "choice": choice,
            "role": role,
            "bits": bits,
            "parts": parts,
        }

        def run():
            return audit.verify(
                {"route": raw_routes}, count, {"grid": grid}, [raw, raw], policy, score
            )

        self.assertEqual(run()["checked"], 2 * 2 * 31 * 64)
        for table, key in (
            (policy, "role"),
            (policy, "parts"),
            (policy, "bits"),
            (score, "amplitude"),
            (score, "rescued"),
            (score, "introduced"),
            (score, "rate"),
            (score, "bitRate"),
        ):
            with self.subTest(key=key):
                prev = table[key]
                table[key] = prev.copy()
                table[key].flat[-1] += 1
                with self.assertRaises(ValueError):
                    run()
                table[key] = prev
