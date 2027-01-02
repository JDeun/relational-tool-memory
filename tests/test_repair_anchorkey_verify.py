"""Synthetic paired displays, evidence restoration and latent target checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_anchorkey_verify as audit


def capture():
    t, order, d, u, z = np.unravel_index(np.arange(1024), (64, 2, 2, 2, 2))
    pair = np.column_stack([np.arange(64) % 8, (np.arange(64) + 1) % 8])
    sign = 2 * u - 1
    plane = np.column_stack([sign, sign * (2 * z - 1)])
    logits = np.column_stack([1 - order, order]).astype(float)
    raw = {
        "fullLogits": logits,
        "swapLogits": logits[:, ::-1],
        "noKeyLogits": logits * 1e-14,
        "fullPlane": plane,
        "swapPlane": plane,
        "noKeyPlane": plane * 0,
        "keyOnlyLogits": logits[::8],
        "blankLogits": logits[::8] * 0,
        "ordinaryFirst": np.arange(6),
        "ordinaryLast": np.arange(6),
        "ordinaryError": np.zeros(6),
    }
    original = np.arange(64) * 16 + np.arange(64) % 8
    both = np.stack([original, original ^ 14], axis=1).ravel()
    rows = np.stack([both, both, both ^ 1, both])
    raw["physicalState"] = np.column_stack([d, u, z])[rows] * 2 - 1
    keys = pair[t[rows]].copy()
    keys[order[rows] == 1] = keys[order[rows] == 1][:, ::-1]
    keys[1] = keys[1, :, ::-1].copy()
    raw["physicalKey"] = keys
    raw["physicalLogits"] = logits[rows]
    raw["physicalLogits"][1] = logits[both, ::-1]
    raw["physicalPlane"] = plane[rows]
    return raw, pair


class AnchorKeyVerify(unittest.TestCase):
    def test_mask_marginalization(self):
        h, stop = audit.tree.decisions(audit.tree.histories()[0])
        h[5, h[5] == 0.8] = np.nextafter(0.8, 1)
        policy = {"h": h, "stop": stop, "obs": audit.tree.OBS, "grid": np.unique(h)}
        grid, index, mass = audit.control_mass(policy)
        np.testing.assert_allclose(grid[index], policy["grid"])
        np.testing.assert_allclose(mass.sum(-1), 0.5)
        np.testing.assert_allclose(mass[:, 0], mass[:, 1, ::-1])
        self.assertAlmostEqual(mass[-1, 0, -1], (1 - (3 / 7) ** 4) / 2)
        self.assertAlmostEqual(mass[-1, 1, -1], 0)
        stop[0, 0] = 0
        with self.assertRaises(ValueError):
            audit.control_mass(policy)

    def test_roles_signs_and_replacement(self):
        raw, pair = capture()
        choice, role, bits = audit.decode(raw, np.array([-1, 0, 1]))
        np.testing.assert_array_equal(role[0, :, 0], 1)
        np.testing.assert_array_equal(role[0, :, 1], -1)
        np.testing.assert_array_equal(role[1], -role[0])
        np.testing.assert_array_equal(role[[2, 4]], 0)
        np.testing.assert_array_equal(role[3], role[0])
        np.testing.assert_array_equal(choice[0], choice[5])
        np.testing.assert_array_equal(bits[0], bits[5])
        np.testing.assert_array_equal(bits[2], 0)
        np.testing.assert_array_equal(choice[0, 1, :, 0, 0], -1)
        np.testing.assert_array_equal(choice[0, 1, :, 1, 0], 1)
        _, _, restoration, drift = audit.physical(raw, pair, choice, role)
        np.testing.assert_array_equal(restoration, 0)
        np.testing.assert_array_equal(drift, 0)
        raw["physicalLogits"][3, :2] *= -1
        raw["ordinaryLast"][4] = 10
        _, _, restoration, drift = audit.physical(raw, pair, choice, role)
        np.testing.assert_array_equal(restoration, [2, 0, 0, 1, 1, 1])
        self.assertEqual(drift[3, 2], 1)
        for key in ("physicalState", "physicalKey"):
            bad = raw[key].copy()
            bad[1, 7, 0] += 2
            with self.assertRaises(ValueError):
                audit.physical({**raw, key: bad}, pair, choice, role)

    def test_target_and_signal_accuracy(self):
        raw, _ = capture()
        choice, role, bits = [
            np.stack([x, x]) for x in audit.decode(raw, np.array([-1, 0, 1]))
        ]
        # Both paths yield the same target pair (u,-u) with two z frequencies.
        latent = np.zeros((2, 2, 2, 4))
        latent[:, 0, :, 1] = latent[:, 1, :, 2] = np.array([2, 5]) / 7
        joint = np.stack([np.eye(3), np.eye(3)], 1) / 2
        side = np.arange(64) % 2
        out = audit.expected(side, latent, joint, choice, role, bits)
        np.testing.assert_allclose(out["target"][0, 0, 0], 1 - side)
        np.testing.assert_allclose(out["target"][0, 0, 1], side)
        np.testing.assert_allclose(out["target"][:, :, [2, 4]], 0.5)
        np.testing.assert_allclose(out["bitRate"][:, :, [0, 1, 3, 4, 5]], 1)
        np.testing.assert_allclose(out["bitRate"][:, :, 2], 0)
        np.testing.assert_allclose(out["rate"][1, 0, 0], 1 - side)
        np.testing.assert_allclose(out["rate"][:, :, 2], 0.5)
        np.testing.assert_allclose(out["rate"][:, 0, 0, 0], [1 - 1 / 7, 1, 1 - 2.5 / 7])

    def test_bad_capture(self):
        raw, _ = capture()
        for key in ("fullPlane", "swapLogits", "keyOnlyLogits", "blankLogits"):
            with self.assertRaises(ValueError):
                audit.decode({**raw, key: raw[key][:-1]}, np.array([1]))

    def test_corruption_of_inputs_or_report(self):
        raw, pair = capture()
        side = np.arange(64) % 2
        self.enterContext(patch.object(audit.archive, "requested", return_value=side))
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        self.enterContext(patch.object(audit.archive, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(audit.archive.tools, "DESCRIPTIONS", list("abcdefgh"))
        )
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 1, 1, 0] = count[:, 2, 2, 0] = 1
        old = {
            "pair": pair,
            "receipt": np.zeros((64, 2, 2)),
            "route": np.full((64, 2), "A\nB\nTask\nChoose\nAnswer"),
            "inputs": np.arange(16).reshape(8, 2).astype(str),
            "outputs": np.arange(32).reshape(8, 2, 2).astype(str),
        }
        example = audit.src.examples(old, list("abcdefgh"))
        data = {
            "pair": pair,
            "receipt": old["receipt"],
            "archive": example,
            "prompt": audit.src.prompts(pair, old["route"], example),
        }
        h, stop = audit.tree.decisions(audit.tree.histories()[0])
        grid = np.unique(h)
        controls = {"h": h, "stop": stop, "obs": audit.tree.OBS, "grid": grid}
        _, _, joint = audit.control_mass(controls)
        single = audit.decode(raw, grid)
        choice, role, bits = [np.stack([v, v]) for v in single]
        actual, picked, _, _ = audit.physical(raw, pair, *single[:2])
        diagnostics = [np.sum(v[k] != v[0]) for k in (1, 2) for v in (picked, actual)]
        policy = {
            "grid": grid,
            "choice": choice,
            "role": role,
            "bits": bits,
            "physicalChoice": np.stack([actual, actual]),
            "physicalRole": np.stack([picked, picked]),
            "passed": np.ones(2, bool),
            "checks": np.tile([0] * 6 + diagnostics, (2, 1)),
        }
        latent = audit.archive.latent(count, signs, audit.archive.activation(count))
        score = audit.expected(side, latent, joint, choice, role, bits)

        def run():
            return audit.verify(old, data, count, controls, [raw, raw], policy, score)

        result = run()
        self.assertEqual(result["checked"], 8 * 2 * 6 * 64)
        self.assertTrue(result["restored"].all())
        for table in (policy, score):
            for key, value in table.items():
                with self.subTest(key=key):
                    table[key] = value.copy()
                    table[key].flat[-1] = (
                        int(value.flat[-1]) + 1 if key != "passed" else False
                    )
                    with self.assertRaises(ValueError):
                        run()
                    table[key] = value
        data["prompt"][1, 0] = data["prompt"][1, 1]
        with self.assertRaises(ValueError):
            run()
