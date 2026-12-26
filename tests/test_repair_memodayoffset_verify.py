"""Synthetic graph solutions, response decisions and transfer gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayfactor_score as factor_score
import rtm_repair_memodayoffset_policy as policy
import rtm_repair_memodayoffset_verify as verify

eq = np.testing.assert_array_equal


def _pairs(rng, n):
    left = rng.integers(8, size=(64, n))
    return np.stack((left, (left + rng.integers(1, 8, size=left.shape)) % 8), axis=-1)


class OffsetVerifyTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(127)
        self.train = _pairs(self.rng, 16)
        self.scores = self.rng.normal(size=(64, 5, 16, 8)).astype(np.float32)

    def test_disconnected_graph_uses_zero_component_means(self):
        self.train[:32] = [7, 2]
        self.train[32:] = [3, 1]
        actual = verify.solve(self.train, self.scores)
        expected = policy.fit(self.train, self.scores)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        eq(actual[:, [0, 4, 5, 6]], 0)
        np.testing.assert_allclose(actual[:, 2] + actual[:, 7], 0, atol=1e-12)

    def test_normal_equations_constant_shift_and_fold_tampering(self):
        offsets = policy.fit(self.train, self.scores)
        cv = policy.cv_joint(self.train, self.scores)
        error, counts = verify.training(self.train, self.scores, offsets, cv)
        self.assertLess(error.max(), 1e-9)
        self.assertEqual(counts[0], 0)
        for delta in (np.ones((3, 8)), np.eye(3, 8)):
            with self.assertRaises(AssertionError):
                verify.training(self.train, self.scores, offsets + delta, cv)
        cv[1, 2, 3] += 1
        with self.assertRaises(AssertionError):
            verify.training(self.train, self.scores, offsets, cv)

    def test_contrast_is_distinct_from_corrected_ties(self):
        offers = np.tile([7, 1], (64, 4, 1))
        scores = np.zeros((64, 7, 4, 8))
        scores[:, [1, 5], :, 7] = 3
        scores[:, 2, :, 7] = 1
        offsets = np.zeros((3, 8))
        offsets[1, 7] = 3
        pred, native, contrast = verify.decode(scores, offers, offsets)
        eq(pred, 1)
        eq(native[:, 5], 7)
        eq(contrast[:, 0, 0], 7)
        eq(contrast[:, 0, 1], 1)

    def test_transfer_is_separate_from_all_cell_adoption(self):
        joint = np.zeros((4, 2, 8), dtype=int)
        hits = np.zeros((4, 2, 9), dtype=int)
        passed = np.ones((4, 2), dtype=bool)
        passed[1, 0] = False
        joint[3, :, 1] = [13, 12]
        result = verify.gates(joint, hits, passed)
        eq(result["transfer"], [True, False])
        eq(result["adopt"], [False, True])
        hits[3, 0, 4] = 1
        eq(verify.gates(joint, hits, passed)["transfer"], False)

    def test_synthetic_report_replays_all_scores(self):
        future = _pairs(self.rng, 4)
        choice = np.arange(64) % 2
        truth = {"source": choice, "target": future[np.arange(64), :, choice]}
        template, offset = np.divmod(np.arange(64), 8)
        arithmetic = np.stack(
            [(offset + 3 * template) % 8] * 2 + [(5 * offset + template) % 8] * 2
        )
        raw = {
            "arithmetic": arithmetic,
            "mathScores": self.rng.normal(size=(4, 64, 7, 8)),
            "scores": self.rng.normal(size=(4, 64, 7, 4, 8)),
        }
        old = {8778: {"train": self.train}, 8780: {"trainScores": self.scores}}
        old[8781] = old[8780]
        current = {
            8803: {"future": future},
            8804: {"choice": choice},
            8805: raw,
            8806: raw,
        }
        pins = {k: str(k) for k in (*old, *current, 8807, 8808, 8809, 8810, 8811)}
        with (
            patch.object(verify.prior, "read", side_effect=old.__getitem__),
            patch.object(verify.factor, "read", side_effect=current.__getitem__),
            patch.object(verify.factor, "labels", return_value=truth),
            patch.object(verify.data, "PINS", pins),
        ):
            _, lock = policy.report()
            cells = [
                verify.decode(row, future, lock["offsets"][0]) for row in raw["scores"]
            ]
            train = verify._joint(self.scores, self.train, lock["offsets"][0])
            merged = {
                "pred": lock["pred"],
                "native": np.stack([[v[1]] * 2 for v in cells]),
                "contrast": np.stack([[v[2]] * 2 for v in cells]),
                "trainJoint": np.stack([train, train]),
            }
            score = factor_score.summarize(future, choice, [raw, raw], merged, truth)
            score.update(verify.gates(score["joint"], score["hits"], score["passed"]))
            records = {8810: lock, 8811: score}
            with patch.object(verify.data, "read", side_effect=records.__getitem__):
                meta, result = verify.report()
                self.assertEqual(meta["run"], 8812)
                eq(result["reproduced"], True)
                score["transfer"][1] ^= True
                with self.assertRaisesRegex(AssertionError, "transfer"):
                    verify.report()
