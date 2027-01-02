"""Independent small synthetic streams with factorized probe scoring."""

import unittest

import numpy as np
from rtm_repair_memofollowprobe_replay import replay
from test_repair_memolinknoise_replay import _MAPS, _NEW, _OLD

_CHOICES = np.array([0, 1, 4, 5, 6])
# The exact source and rule for this synthetic fixture are 00 and 101.
_ANSWERS = np.array([0, 0, 1, 1, 0])


def _reference(source, rule, table):
    scores = np.zeros((2, 2, 23, 5))
    actions = np.zeros((5, 2, 4, 2, 23), dtype=bool)
    for i, q in enumerate(_CHOICES):
        for answer in (0, 1):
            p, r = source.copy(), rule.copy()
            if q < 2:
                p[((np.arange(4) >> (1 - q)) % 2) != answer] = 0
            else:
                shift = {4: 0, 5: 2, 6: 1}[q]
                r[((np.arange(8) >> shift) % 2) != answer] = 0
            weight = p.sum() * r.sum()
            if weight == 0:
                continue
            source_map = np.einsum("r,rst->st", r / r.sum(), np.eye(4)[_MAPS])
            projected = np.vstack(((p / p.sum()) @ source_map, source_map[1:]))
            rates = projected.max(axis=1)
            scores[:, 0, :, i] += weight * (rates[0] + rates[1:].mean()) / 2
            yes = np.einsum("ts,mqsr->mtqr", projected, table)
            best = np.maximum(yes, 1 - yes).mean(axis=2)
            scores[:, 1, :, i] += weight * (best[:, 0] + best[:, 1:].mean(axis=1)) / 2
            if answer == _ANSWERS[i]:
                actions[i] = yes > 0.5 + 1e-12
    picks = (scores >= scores.max(axis=-1, keepdims=True) - 1e-12).argmax(-1)
    output = np.empty((2, 4, 2, 2, 23), dtype=bool)
    for m, policy, reader in np.ndindex(2, 2, 23):
        output[m, :, :, policy, reader] = actions[
            picks[m, policy, reader], m, :, :, reader
        ]
    return _CHOICES[picks], _ANSWERS[picks], output


def fixture():
    rng = np.random.default_rng(86)
    prob = rng.dirichlet(np.ones(4), size=256)
    table = rng.integers(2, size=(2, 128, 2, 4, 23)).astype(bool)
    table[..., 0] = False
    table[:, :, 1, :, 0] = True
    index = np.concatenate([rng.permutation(128), rng.permutation(128)])
    t = np.arange(256)
    count = t % 9
    reports = np.stack((1 - t // 2 % 2, 1 - t % 2), axis=1)
    calibration = np.zeros((256, 4, 2), dtype=int)
    calibration[t % 2 == 1, 0, 0] = 1
    weights = np.full((3, 3), 1 / 9)
    rules = []
    choices, answers, predictions = [], [], []
    for i in t:
        # Keep the risk axes separate and apply their refreshes in turn.
        stable = (1 + 6 / (1 + 7.0 ** (8 - 2 * count[i]))) / 8
        new = 0.5 + (stable - 0.5) * np.array([0.5, 0, -0.5])
        prior = (1 - new[:, None]) * _OLD + new[:, None] * _NEW
        shared = 256 / 337 if i % 2 == 0 else 0
        common = np.array([shared, 0.5, 1 - shared])[:, None]
        error = (
            common * np.array([0.75, 0, 0, 0.25])
            + (1 - common) * np.array([9, 3, 3, 1]) / 16
        )
        likelihood = np.repeat(error[:, np.arange(4) ^ (3 - i % 4)], 2, axis=1)
        cells = prior[:, None] * likelihood[None] * weights[..., None]
        cells /= cells.sum()
        rules.append(cells.sum(axis=(0, 1)))
        q, a, y = _reference(prob[i], rules[-1], table[:, index[i]])
        choices.append(q)
        answers.append(a)
        predictions.append(y)
        weights = cells.sum(axis=2)
        for axis in (0, 1):
            weights += (weights.mean(axis=axis, keepdims=True) - weights) / 64

    def repeat(a):
        return np.concatenate([a] * 32)

    y = {
        "rule": repeat(np.array(rules)),
        "choice": repeat(np.array(choices)).swapaxes(0, 1),
        "answer": repeat(np.array(answers)).swapaxes(0, 1),
        "prediction": repeat(np.array(predictions)).swapaxes(0, 1),
    }
    return (
        repeat(prob),
        repeat(count),
        repeat(calibration),
        repeat(reports),
        table,
        repeat(index),
        y,
    )


class FollowProbeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()

    def test_causal_rule_and_action_probes(self):
        h = self.args[-1]
        result = replay(*self.args)
        self.assertFalse(np.shares_memory(result, h["prediction"]))
        np.testing.assert_array_equal(result, h["prediction"])
        # A quantity-only decision needs no information and takes the
        # lowest probe on a tie. Both models retain the known quantity.
        np.testing.assert_array_equal(h["choice"][:, :, 1, 0], 0)
        np.testing.assert_array_equal(result[:, :, :, 0, :, 0], False)
        np.testing.assert_array_equal(result[:, :, :, 1, :, 0], True)
        np.testing.assert_array_equal(np.unique(h["choice"][:, :, 1]), _CHOICES)
        self.assertTrue((h["choice"][:, :, 1] != h["choice"][:, :, 0]).any())

    def test_reject_modified_predictions_and_observations(self):
        *inputs, y = self.args
        for key in ("choice", "prediction", "rule"):
            bad = y[key].copy()
            if key == "rule":
                bad[0] = 1 / 8
            elif key == "choice":
                bad[0, 0, 1, 0] = 1
            else:
                bad.flat[0] ^= 1
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                replay(*inputs, {**y, key: bad})
        reply = y["answer"].copy()
        reply[0, 0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "answers"):
            replay(*inputs, {**y, "answer": reply})

    def test_bad_inputs(self):
        prob, count, calibration, reports, table, index, y = self.args
        with self.assertRaisesRegex(ValueError, "table"):
            replay(prob, count, calibration, reports, table[..., :22], index, y)
        with self.assertRaisesRegex(ValueError, "reports"):
            replay(prob, count, calibration, reports[:, :1], table, index, y)
        with self.assertRaisesRegex(ValueError, "index"):
            replay(prob, count, calibration, reports, table, index + 1, y)
