"""Exact stopping and error checks on synthetic history and decision panels."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_anchorage_verify as audit


def synthetic():
    # Exchangeable signals. For either path the weights on {-1,0,+1}
    # sum to 40. A single nonzero response gives exactly 95% confidence.
    obs = audit.tree.OBS
    plus = np.where(obs == 1, 19, np.where(obs == 0, 20, 1)).prod(-1)
    weights = np.stack([plus, plus[::-1]])
    return np.repeat(weights[None], 9, axis=0)


class AnchorageVerify(unittest.TestCase):
    def test_stale_labels(self):
        mass = audit.worlds()
        np.testing.assert_array_equal(mass.sum(-1), audit.DEN)
        np.testing.assert_array_equal(4 * mass[0], 3 * mass[1] + mass[2])
        np.testing.assert_array_equal(mass[:, 1], mass[:, 0, ::-1])
        for env, stale in ((3, 1), (2, 2), (4, 3)):
            signs = np.where(np.arange(4) < stale, -1, 1)
            np.testing.assert_allclose(
                mass[env, 0] @ audit.tree.OBS / audit.DEN, signs * 0.8 * 4 / 7
            )

    def test_ties_by_age_and_impossible_observation(self):
        counts = audit.conditional(synthetic()[0])
        value, action = audit.solve(counts)
        np.testing.assert_array_equal(action[:, audit.ROOT], [3, 0, 3])
        np.testing.assert_array_equal(value[:, audit.ROOT], value[0, audit.ROOT])
        no_signal = audit.ROW[(0, 0, 0, 0)]
        np.testing.assert_array_equal(value[:, no_signal], 0.25)
        np.testing.assert_array_equal(action[:, no_signal], -1)
        value, action = audit.solve(audit.conditional(np.ones((2, 81), int)))
        np.testing.assert_array_equal(value, 0.25)
        np.testing.assert_array_equal(action, -1)
        with self.assertRaises(ValueError):
            audit.conditional(np.zeros((2, 81), int))
        counts[0] = (1, 3)
        with self.assertRaises(ValueError):
            audit.solve(counts)

    def test_observation_order_and_total_loss(self):
        mass = synthetic()
        value, _, sequence, h = audit.trace(mass)
        with patch.object(audit, "DEN", 40**4):
            cost = audit.costs(mass, sequence, h)
        np.testing.assert_allclose(cost["risk"][0, :3], value[:, audit.ROOT])
        np.testing.assert_array_equal(cost["calls"][0, [3, 4, 6]], [8, 4, 0])
        np.testing.assert_array_equal(cost["brier"][:, 6], 0.25)
        np.testing.assert_allclose(cost["risk"], cost["brier"] + 0.005 * cost["calls"])
        j = np.flatnonzero((audit.tree.OBS == [1, 0, 0, -1]).all(1)).item()
        np.testing.assert_array_equal(sequence[3, j], [0, 1, 2, 3])
        np.testing.assert_array_equal(sequence[4, j], [3, 2, -1, -1])
        np.testing.assert_array_equal(sequence[5, j], [0, -1, -1, -1])
        self.assertEqual(h[4, j], Fraction(-9, 10))
        self.assertEqual(h[5, j], Fraction(9, 10))
        for rule, row in np.ndindex(h.shape):
            path = sequence[rule, row]
            seen = path[path >= 0]
            self.assertEqual(len(seen), len(set(seen)))
            same = (audit.tree.OBS[:, seen] == audit.tree.OBS[row, seen]).all(1)
            self.assertTrue((sequence[rule, same] == path).all())
            self.assertTrue((h[rule, same] == h[rule, row]).all())

    def test_setting_targets_and_missing_belief(self):
        mass = synthetic()
        choice = np.zeros((2, 19, 3, 2, 2, 2, 64, 2), np.int8)
        choice[0, 0] = np.array([-1, 1])[:, None, None]
        latent = np.zeros((2, 2, 2, 4))
        latent[:, 0, :, 1] = latent[:, 1, :, 2] = 0.5
        h = np.tile(audit.tree.OBS[:, 0], (7, 1))
        side = np.arange(64) % 2
        grid = np.array([-1, 0, 1])
        with patch.object(audit, "DEN", 40**4):
            out = audit.expected(mass, h, grid, choice, latent, side)
            np.testing.assert_array_equal(out, 0.5)
            latent[:, 0, :, 1] = latent[:, 1, :, 2] = 0
            latent[:, 0, :, 0] = latent[:, 1, :, 3] = 0.5
            out = audit.expected(mass, h, grid, choice, latent, side)
            np.testing.assert_array_equal(out[:, :, 0, 0], 1)
            np.testing.assert_array_equal(out[:, :, 1], 0.5)
            with self.assertRaises(ValueError):
                audit.expected(mass, h, grid[:2], choice, latent, side)

    def test_reject_changed_policy_and_rates(self):
        mass = synthetic()
        self.enterContext(patch.object(audit, "DEN", 40**4))
        self.enterContext(patch.object(audit, "worlds", return_value=mass))
        side = np.arange(64) % 2
        self.enterContext(patch.object(audit.archive, "requested", return_value=side))
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        self.enterContext(patch.object(audit.archive, "path_signs", return_value=signs))
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        anchor = {
            "sign": np.zeros((2, 13, 3, 1024, 2)),
            "route": np.zeros((2, 13, 3, 1024)),
            "choice": np.zeros((2, 13, 3, 2, 2, 2, 64, 2), np.int8),
        }
        anchor["choice"][:, 7] = np.array([-1, 1])[:, None, None]
        raw = {
            key + field: np.zeros((1024 if key in audit.binding.MODES[:3] else 128, 2))
            for key in audit.binding.MODES
            for field in ("Logits", "Plane")
        }
        value, action, sequence, belief = audit.trace(mass)
        h = belief.astype(float)
        grid = np.unique(np.r_[h.ravel(), -1, 0, 1])
        choice = audit.votes(anchor, [raw, raw], grid)
        policy = {
            "obs": audit.tree.OBS,
            "nodes": np.array(audit.NODES),
            "action": action,
            "sequence": sequence,
            "h": h.round(14),
            "grid": grid.round(14),
            "value": value,
            "choice": choice,
        }
        latent = audit.archive.latent(count, signs, audit.archive.activation(count))
        score = {
            "mass": mass / audit.DEN,
            "rate": audit.expected(mass, h, grid, choice, latent, side),
            **audit.costs(mass, sequence, belief),
        }

        def run():
            return audit.verify({}, count, anchor, [raw, raw], policy, score)

        result = run()
        self.assertEqual(result["checked"], 9 * 7 * 2 * 19 * 64)
        self.assertLess(result["maxError"], 1e-12)
        for table, key in (
            (policy, "sequence"),
            (policy, "action"),
            (policy, "choice"),
            (policy, "value"),
            (score, "rate"),
            (score, "risk"),
        ):
            with self.subTest(key=key):
                old = table[key]
                table[key] = old.copy()
                table[key].flat[0] += 1 if old.dtype.kind == "i" else 1e-8
                with self.assertRaises(ValueError):
                    run()
                table[key] = old
