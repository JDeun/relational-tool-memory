"""Synthetic checks of R9517 exposure, matched random controls and decisions."""

import unittest

import numpy as np
import rtm_repair_memodaytailselect_verify as audit
from rtm_repair_memodaytailselect_score import contexts, paired

eq = np.testing.assert_array_equal


class SelectAudit(unittest.TestCase):
    def test_language_matched_random_and_twins(self):
        truth = np.ones((4, 2, 32))
        tick = np.zeros((4, 2, 32), int)
        facts = np.ones((16, 16, 2))
        facts[..., 1] = 0
        closed = np.zeros((16, 16), bool)
        opened = np.zeros((4, 9, 16, 16), bool)
        opened[0, ..., :4] = True
        gate = np.zeros((2, 16, 16), bool)
        gate[0, :, :4] = True
        gate[1, :, 4:8] = True
        truth[1, 0] = -1
        truth[2] = -1
        out, rate = audit.aggregate(opened, closed, gate, facts, truth, tick)
        eq(rate, [[0.5, 0], [0, 0.5]])
        eq(out[0, :, 0, 0], [8, 0, 8, 0, 4, 0])
        eq(out[0, :, 1, 0], 16)
        eq(out[0, :, 2, 0], [24, 32, 24, 32, 28, 32])

    def test_item_replay(self):
        rng = np.random.default_rng(14)
        tick = rng.integers(9, size=(8, 2, 32))
        truth = rng.choice([-1, 1], size=tick.shape)
        labels = rng.integers(2, size=(16, 16, 2))
        p = {
            "margin": rng.normal(size=(2, 2, 16, 16)),
            "opened": rng.normal(size=(2, 4, 9, 16, 16)) > 0,
            "closed": rng.normal(size=(2, 16, 16)) > 0,
        }
        expected, _, rate = contexts(p, labels, tick, truth)
        for i in range(2):
            x, y = audit.aggregate(
                p["opened"][i], p["closed"][i], p["margin"][i] > 0, labels, truth, tick
            )
            eq(x, expected[i])
            eq(y, rate[i])

    def test_reject_changed_confidence_limits(self):
        x = np.random.default_rng(15).integers(256, size=(2, 4, 6, 512, 16)) / 8
        gain, ci = paired(x)
        s = {"context": x, "mean": x.sum(-1).mean(-1), "ci": ci, "gain": gain}
        audit.validate_intervals(s)
        ci[0, 0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            audit.validate_intervals(s)

    def test_require_no_accuracy_drop(self):
        improved = np.zeros((2, 4), bool)
        improved[1] = True
        s = {
            "gain": np.full((2, 4, 3), 8.0),
            "ci": np.ones((2, 4, 3, 2)),
            "accuracy": np.array([[0.5, 0.4], [0.5, 0.5]]),
            "selective": np.ones((2, 4, 2), bool),
            "improved": improved,
        }
        audit.check_decisions(s)
        s["ci"][0, 0, 1, 0] = 0
        with self.assertRaises(AssertionError):
            audit.check_decisions(s)
