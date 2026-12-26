"""Artificial veto fits and decisions with known accepted branches."""

import math
import unittest

import numpy as np
from rtm_repair_memodayveto_rule import check, features, training


def _scalar(two, three, old, new, signal):
    a, b = np.argmax(two), np.argmax(three)
    d, e = two[a] - two[b], three[b] - three[a]
    row = [d / (1 + d), e / (1 + e)]
    for logits in (two, three):
        row.append(1 / sum(math.exp(v - max(logits)) for v in logits))
    for frame, field in ((old, 0), (old, 1), (old, 2), (new, 2)):
        row.extend([frame[a, field], frame[b, field]])
    row.append(math.sqrt(sum((new[0, i] - old[0, i]) ** 2 for i in range(3, 11)) / 8))
    row.append(signal)
    return np.array(row)


def _case():
    rng = np.random.default_rng(71899)
    signal = rng.random(8)
    slots = rng.normal(size=(2, 8, 4, 11))
    slots[0, :, :, :2] = slots[1, :, :, :2]
    weights = rng.normal(size=(3, 3, 3, 15))
    weights[:, :, 1, 5:] = 0
    weights[:, :, 2, 1:5] = 0
    weights[0, 0] = 0
    weights[0, 1, :, 0] = -1000
    logits = np.zeros((3, 8, 22, 4))
    scores = np.empty((3, 4, 8, 3))
    decision = np.empty((3, 4, 8, 4), dtype=bool)
    for seed in range(3):
        for path, start in enumerate((0, 6, 12, 19)):
            for row in range(8):
                two, three = rng.normal(size=(2, 4))
                if row == 0:
                    two, three = np.array([3, 0, 0, 0]), np.array([1, 0, 0, 0])
                elif row == 1:
                    two, three = np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0])
                elif row == 2:
                    two, three = np.array([2, 1, 0, 0]), np.array([0, 1e-4, 0, 0])
                x = _scalar(two, three, slots[1, row], slots[0, row], signal[row])
                beta = weights[seed, path if path < 3 else 0]
                score = beta @ np.r_[1, x]
                scores[seed, path, row] = score
                take = (
                    [True] * 4
                    if two.argmax() == three.argmax()
                    else [*list(score >= 0), x[3] >= x[2]]
                )
                decision[seed, path, row] = take
                dest = logits[seed, row]
                dest[start + 1], dest[start + 2] = three, two
                for k, use in enumerate(take):
                    if k and path == 3:
                        continue
                    dest[start if not k else start + k + 2] = three if use else two
    return (
        {
            "logits": np.tile(logits, (1, 1024, 1, 1)),
            "slots": np.tile(slots, (1, 1024, 1, 1)).reshape(2, 128, 64, 4, 11),
            "scores": np.tile(scores, (1, 1, 1024, 1)),
            "decision": np.tile(decision, (1, 1, 1024, 1)),
        },
        weights,
        np.tile(signal, 1024),
    )


class VetoRuleTests(unittest.TestCase):
    def test_coordinates_and_extreme_logits(self):
        rng = np.random.default_rng(955)
        two, three = rng.normal(size=(2, 11, 4)) * 4000
        old, new = rng.normal(size=(2, 11, 4, 11))
        signal = rng.random(11)
        ref = [_scalar(*row) for row in zip(two, three, old, new, signal, strict=True)]
        np.testing.assert_allclose(
            features(two, three, old, new, signal), ref, atol=1e-14
        )

    def test_stationarity_and_feature_masks(self):
        x = np.zeros((2, 14))
        x[:, 0] = [-1, 1]
        y = np.array([0, 1])
        # Unique stationary slope solves w = 2 / (1 + exp(w)).
        lo, hi = 0.0, 1.0
        for _ in range(64):
            mid = (lo + hi) / 2
            if mid * (1 + math.exp(mid)) < 2:
                lo = mid
            else:
                hi = mid
        weights = np.zeros((3, 15))
        weights[:2, 1] = lo
        self.assertLess(training(x, y, weights), 1e-12)
        for i, j in ((0, 1), (1, 5), (2, 1)):
            changed = weights.copy()
            changed[i, j] += 0.01
            with self.assertRaises(AssertionError):
                training(x, y, changed)
        weights.fill(0)
        weights[:, 0] = math.log(3)
        self.assertLess(training(np.zeros((4, 14)), [1, 0, 1, 1], weights), 1e-12)

    def test_four_paths_and_decision_ties(self):
        raw, weights, signal = _case()
        self.assertTrue(raw["decision"][0, 1, 0].all())
        self.assertTrue(raw["decision"][0, 0, 1].all())
        self.assertFalse(raw["decision"][0, 0, 2, 3])
        raw["logits"][0, 0, 0] += 0.002
        self.assertLess(check(raw, weights, signal), 1e-10)

    def test_reject_changed_scores_decisions_and_outputs(self):
        raw, weights, signal = _case()
        for key, idx, value in (
            ("scores", (0, 3, 0, 0), 0.01),
            ("scores", (0, 0, 1, 0), -1e-11),
            ("decision", (0, 0, 1, 3), False),
            ("logits", (0, 0, 3, 0), 1.004),
            ("logits", (0, 2, 0, 0), 0.0002),
        ):
            with self.subTest(key=key, index=idx):
                original = raw[key][idx]
                raw[key][idx] = value
                with self.assertRaises(AssertionError):
                    check(raw, weights, signal)
                raw[key][idx] = original
