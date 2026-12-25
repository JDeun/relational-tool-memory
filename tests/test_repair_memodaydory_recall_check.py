"""Synthetic post-seal checks with no model weights, questions or answers."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_recall_check import check


def fixture():
    # For pair j, hA=e_j+e4 and hB=e_j-e4. Thus the unit sum is e_j,
    # the contrast direction e4, and both endpoint norms sqrt(2).
    single = np.repeat(np.eye(4, 3072, dtype=np.float32), 2, axis=0)
    single[::2, 4], single[1::2, 4] = 1, -1
    h = np.tile(single, (10, 8, 1, 1))
    weight = np.zeros(6146, np.float32)
    weight[:4] = [0.25, -0.5, 1.25, np.nextafter(np.float32(0.25), np.float32(0))]
    batch, j = np.indices((8, 4))
    numeric, signal = j < 2, (j % 2 == 0) | (batch % 4 < 2)
    shared = numeric & ~signal
    near = (j == 1) & signal
    boundary = (j == 0) & (batch < 4)
    relation = np.zeros((10, 8, 4), np.float32)
    gate = np.zeros_like(relation)
    relation[2:6] = weight[:4]
    gate[2:6] = [0.25, -0.5, 1, 0]
    gate[5] *= -1
    probe = np.zeros((8, 8), np.float32)
    probe[:, 0:6:2] = np.log(3)
    for k, mask in ((1, shared), (9, shared | near)):
        gate[k] = np.where(mask, -1, [0.5, 0.5, 0.5, 0])
        relation[k] = gate[k]
    scores = np.tile(
        np.array([[2, -2], [0.125, -4], [0.3, -0.9], [1e8, 1]], np.float32),
        (10, 8, 1, 1),
    )
    delta = np.zeros_like(h)
    for k in (1, 2, 5, 9):
        delta[k, :, ::2, 4] = gate[k] * np.float32(0.05 * np.sqrt(2))
        delta[k, :, 1::2] = -delta[k, :, ::2]
        scores[k, ..., 0] += gate[k]
    unadjusted = scores.copy()
    for k in (3, 4):
        for b, p in np.ndindex(8, 4):
            coeff = gate[k, b, p] if k == 3 else np.sign(gate[k, b, p])
            if coeff:
                x, y = scores[0, b, p]
                mean = (x + y) * np.float32(0.5)
                move = (np.float32(1) + coeff) * ((x - y) * np.float32(0.5))
                scores[k, b, p] = [mean + move, mean - move]
    scores[7, signal & ~numeric] += np.float32(0.4)
    scores[8] = scores[7]
    for b, p in zip(*np.nonzero(shared | near), strict=True):
        x, y = scores[7, b, p]
        scores[8, b, p] = (x + y) * np.float32(0.5)
    order = np.tile(np.arange(10, dtype=np.int64), (3, 8, 1))
    raw = {
        "scores": scores,
        "unadjusted": unadjusted,
        "h42": h,
        "delta": delta,
        "probe": probe,
        "gate": gate,
        "raw": relation,
        "order": order.copy(),
        "signal": signal,
        "numeric": numeric,
        "shared": shared,
        "near": near,
        "boundary": boundary,
    }
    for key, shape in (
        ("ns", (3, 10, 8)),
        ("peak", (3, 10, 8)),
        ("baseline", (3, 10, 8)),
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("briefLengths", (8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
    ):
        raw[key] = np.ones(shape, np.int64)
    return raw, weight, order


class RecallCheck(unittest.TestCase):
    def test_diagnostics_threshold_and_strict_bypass(self):
        raw, weight, order = fixture()
        info = check(raw, weight, order)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["activePairs"], 24)
        self.assertEqual(info["positivePairs"], 16)
        self.assertEqual(info["negativePairs"], 8)
        self.assertEqual(info["abstainedPairs"], 8)
        self.assertEqual(info["unchangedPairs"], 8)
        self.assertEqual(info["maxRelationError"], 0)
        self.assertAlmostEqual(info["maxWriteFraction"], 1, places=6)
        # The fourth pair loses its small score if mean and contrast are
        # recombined, so a zero coefficient must preserve both scores.
        raw["scores"][3, 0, 3, 1] = 0
        with self.assertRaisesRegex(ValueError, "direct"):
            check(raw, weight, order)

    def test_detect_forged_feature_or_gate(self):
        raw, weight, order = fixture()
        for i in (0, 3072 + 4, -2, -1):
            bad = weight.copy()
            bad[i] += 1
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(raw, bad, order)
        for key, index in (
            ("probe", (0, 0)),
            ("raw", (2, 0, 1)),
            ("gate", (1, 0, 0)),
            ("gate", (4, 0, 0)),
            ("gate", (5, 0, 0)),
            ("gate", (6, 0, 0)),
            ("gate", (9, 0, 1)),
            ("h42", (3, 0, 0, 0)),
            ("h42", (9, 0, 0, 0)),
        ):
            bad = raw[key].copy()
            bad[index] += 0.125
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                check({**raw, key: bad}, weight, order)
        bad = raw["raw"].copy()
        bad[2:6, 0, 2] += 1
        with self.assertRaisesRegex(ValueError, "relation"):
            check({**raw, "raw": bad}, weight, order)

    def test_direction_and_disabled_writes(self):
        raw, weight, order = fixture()
        for k in range(10):
            bad = raw["delta"].copy()
            bad[k, 0, 0, 0] = 0.125
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, "delta": bad}, weight, order)
        # Opposition and the forward/reverse relationship are preserved.
        bad = raw["delta"].copy()
        bad[[2, 5]] *= 0.5
        with self.assertRaisesRegex(ValueError, "clipped"):
            check({**raw, "delta": bad}, weight, order)

    def test_score_and_control_corruptions(self):
        raw, weight, order = fixture()
        for k in (0, 3, 4, 6, 7, 8):
            bad = raw["scores"].copy()
            bad.view(np.uint32)[k, 0, 2, 0] ^= 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, "scores": bad}, weight, order)
        for k, p in ((1, 3), (2, 3), (5, 3), (9, 0)):
            bad = {key: raw[key].copy() for key in ("scores", "unadjusted")}
            for arr in bad.values():
                arr[k, 0, p, 0] += 10
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, **bad}, weight, order)
        for k in range(10):
            bad = raw["unadjusted"].copy()
            bad[k, 0, 0, 0] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, "unadjusted": bad}, weight, order)

    def test_shapes_finiteness_and_schedule(self):
        raw, weight, order = fixture()
        for key, value in raw.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: value[:-1]}, weight, order)
        for bad in (None, weight[:-1], weight.astype(float), weight * np.nan):
            with self.assertRaises(ValueError):
                check(raw, bad, order)
        for key, invalid in (
            ("scores", np.inf),
            ("ns", 0),
            ("baseline", 10),
            ("shared", True),
        ):
            bad = raw[key].copy()
            bad.flat[0] = invalid
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, weight, order)
        with self.assertRaises(ValueError):
            check(raw, weight, order[..., ::-1])
        order[2, 6, 0] = 1
        with self.assertRaises(ValueError):
            check({**raw, "order": order}, weight, order)
