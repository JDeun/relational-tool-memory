"""Independent live-control checks on synthetic judgments and acquisition paths."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_livepair_verify as audit


def synthetic():
    # All pairs equally informative. Positive, silent and negative have
    # weights 19, 16 and 5 under the positive path. Histories cost less.
    row = np.where(audit.OBS == 1, 19, np.where(audit.OBS == -1, 5, 16))
    counts = row.prod(1)
    return np.repeat(np.stack([counts, counts[::-1]])[None], 13, axis=0)


class LivePairVerify(unittest.TestCase):
    def test_fresh_and_shared_errors(self):
        w = audit.worlds()
        np.testing.assert_array_equal(w.sum(-1), audit.DEN)
        np.testing.assert_array_equal(w[:, 0], w[:, 1, ::-1])
        np.testing.assert_array_equal(5 * w[0], 3 * w[1] + w[5] + w[7])
        # Reversing every old label and both true paths preserves the
        # observed, path-marginal distribution over old records.
        hist = w.reshape(13, 2, 81, 9).sum(-1)
        np.testing.assert_array_equal(hist[8], hist[7, ::-1])
        np.testing.assert_array_equal(hist[12, 0], hist[12, 1])
        for env, mean in ((0, 18 / 35), (10, -4 / 7), (11, 0), (12, 18 / 35)):
            np.testing.assert_allclose(w[env, 0] @ audit.OBS[:, 4:] / audit.DEN, mean)
        self.assertFalse(w[11, :, (audit.OBS[:, 4:] != 0).any(1)].any())

    def test_optimal_constraints(self):
        count = audit.conditional(synthetic()[0])
        value, action = audit.solve(count)
        np.testing.assert_array_equal(action[:, audit.ROOT], [3, 3, 5])
        for i, node in enumerate(audit.NODES):
            left = 8 - audit.spent(node)
            self.assertGreaterEqual(left, 0)
            for j in action[:, i]:
                if j >= 0:
                    self.assertLessEqual(audit.COST[j], left)
                    self.assertEqual(node[j], 2)
            if left < 4:
                self.assertEqual(action[2, i], -1)
            self.assertLessEqual(value[0, i], min(value[1:, i]) + 1e-12)
        with self.assertRaises(ValueError):
            audit.conditional(np.zeros((2, 729), int))
        count[0] = (1, 1)
        with self.assertRaises(ValueError):
            audit.solve(count)

    def test_weighted_cost_and_trace(self):
        w = synthetic()
        value, _, sequence, belief = audit.trace(w)
        with patch.object(audit, "DEN", 40**6):
            metrics, grid, joint = audit.aggregate(w, sequence, belief)
        np.testing.assert_array_equal(metrics["calls"][0, [3, 4, 6]], [8, 8, 0])
        np.testing.assert_allclose(metrics["risk"][0, :3], value[:, audit.ROOT])
        np.testing.assert_allclose(
            metrics["risk"], metrics["brier"] + 0.005 * metrics["calls"]
        )
        np.testing.assert_array_equal(metrics["brier"][:, 6], 0.25)
        np.testing.assert_allclose(joint.sum((2, 3)), 1)
        np.testing.assert_array_equal(grid, -grid[::-1])
        i = np.flatnonzero((audit.OBS == [-1, -1, 0, 0, 1, 0]).all(1)).item()
        np.testing.assert_array_equal(sequence[3, i], [3, 2, 5, -1])
        np.testing.assert_array_equal(sequence[4, i], [5, 4, -1, -1])
        self.assertEqual(belief[3, i], 0)
        self.assertEqual(belief[4, i], Fraction(7, 12))
        self.assertFalse((sequence[[1, 5]] >= 4).any())
        self.assertFalse(((sequence[2] >= 0) & (sequence[2] < 4)).any())
        sequence[3, 0] = [0, 1, 2, 4]
        with self.assertRaises(ValueError):
            audit.aggregate(w, sequence, belief)

    def test_forgery(self):
        self.enterContext(patch.object(audit, "DEN", 40**6))
        weights = synthetic()
        self.enterContext(patch.object(audit, "worlds", return_value=weights))
        side = np.arange(64) % 2
        self.enterContext(
            patch.object(audit.old.archive, "requested", return_value=side)
        )
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        self.enterContext(
            patch.object(audit.old.archive, "path_signs", return_value=signs)
        )
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        value, action, sequence, belief = audit.trace(weights)
        metrics, grid, joint = audit.aggregate(weights, sequence, belief)
        self.enterContext(
            patch.object(audit, "trace", return_value=(value, action, sequence, belief))
        )
        self.enterContext(
            patch.object(audit, "aggregate", return_value=(metrics, grid, joint))
        )
        choice = np.zeros((2, 19, len(grid), 2, 2, 2, 64, 2), np.int8)
        choice[0, 0] = np.array([-1, 1])[:, None, None]
        self.enterContext(patch.object(audit.old, "votes", return_value=choice))
        latent = audit.old.archive.latent(
            count, signs, audit.old.archive.activation(count)
        )
        rate = audit.expected(choice, latent, side, joint)
        np.testing.assert_allclose(rate[:, :, 0, 0], 1.0)
        np.testing.assert_allclose(rate[:, :, 1], 0.5)
        policy = {
            "obs": audit.OBS,
            "nodes": np.asarray(audit.NODES),
            "sequence": sequence,
            "h": belief.astype(float).round(14),
            "grid": grid.round(14),
            "action": action,
            "value": value,
            "choice": choice,
        }
        score = {"mass": weights / audit.DEN, "rate": rate, **metrics}

        def run():
            return audit.verify({}, count, None, None, policy, score)

        self.assertEqual(run()["checked"], 13 * 7 * 2 * 19 * 64)
        for table, key in (
            (policy, "sequence"),
            (policy, "choice"),
            (policy, "action"),
            (score, "rate"),
            (score, "risk"),
        ):
            with self.subTest(key=key):
                original = table[key]
                table[key] = original.copy()
                table[key].flat[0] += 1
                with self.assertRaises(ValueError):
                    run()
                table[key] = original
