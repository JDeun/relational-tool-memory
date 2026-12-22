"""Synthetic checks of censored training labels and surrogate decisions."""

import unittest

import numpy as np
from rtm_repair_memotutor_replay import replay


def _fixture():
    rng = np.random.default_rng(465)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    bits = rng.integers(2, size=(256, 8, 5))
    bits[..., 4] = state // 4
    bits[..., 1] = bits[..., 0] ^ (state // 2 % 2)
    bits[..., 3] = bits[..., 2] ^ (state % 2)
    profiles = np.array(
        [
            [int(v) for v in rule]
            for rule in (
                "11110000",
                "00001111",
                "11001100",
                "00110011",
                "10101010",
                "01010101",
                "01100110",
                "10011001",
            )
        ]
    )
    label = rng.permutation(128) % 8
    choice = rng.integers(8, size=256)
    d = {"bits": bits, "train": profiles[label[:, None], state[:128]]}
    x = {
        "peak": rng.uniform(-1, 1, size=(256, 4, 2)),
        "probe": 2 * profiles[1::2, choice].T - 1,
        "choice": choice,
        "reply": 2 * profiles[label, choice[:128]] - 1,
    }
    params = rng.normal(size=(5, 4, 194))
    return d, x, params, state, label


def _single(d, x, p, row, reply):
    scores = []
    values = []
    for k in range(8):
        axis = k // 2
        sign = (k % 2) * 2 - 1
        similarity = x["peak"][128 + row, axis, k % 2]
        match = sign * x["probe"][128 + row, axis] * reply
        scores.append(32 * p[0] * similarity + 6 * p[1] * match)
        candidates = []
        for bits in d["bits"][128 + row]:
            a, b, c, e, q = 2 * bits - 1
            state = [q, -a * b, -c * e, a * b * c * e][axis]
            z = p[146:170].copy()
            for i, feature in enumerate([state, sign, a, b, c, e]):
                z += p[2 + i * 24 : 26 + i * 24] * feature
            candidates.append(np.dot(np.tanh(z), p[170:]))
        values.append(candidates)
    return np.argmax(scores), np.average(values, axis=0, weights=np.exp(scores))


class TutorReplayTest(unittest.TestCase):
    def test_rule_identification_excludes_observation(self):
        d, x, params, state, label = _fixture()
        d["train"][state[:128] == x["choice"][:128, None]] ^= 1
        x["reply"] *= -1
        out = replay(d, x, params)
        np.testing.assert_array_equal(out["label"], label, strict=True)
        self.assertEqual(out["logits"].shape, (5, 4, 128, 3, 8))
        self.assertEqual(out["logits"].dtype, np.float64)
        self.assertEqual(out["pick"].shape, (5, 4, 128, 3))
        self.assertEqual(out["pick"].dtype, np.int64)

    def test_scalar_reference_for_all_fits_and_reply_branches(self):
        d, x, params, _, _ = _fixture()
        out = replay(d, x, params)
        for seed, arm in np.ndindex(5, 4):
            row = (53 * seed + 17 * arm) % 128
            for branch, reply in enumerate((0, -1, 1)):
                pick, logits = _single(d, x, params[seed, arm], row, reply)
                self.assertEqual(out["pick"][seed, arm, row, branch], pick)
                np.testing.assert_allclose(
                    out["logits"][seed, arm, row, branch], logits, atol=1e-12, rtol=0
                )

    def test_first_argmax_and_no_outer_tanh(self):
        d, x, params, _, _ = _fixture()
        params.fill(0)
        params[..., 1] = 1
        params[..., 146] = 1
        params[..., 170] = 4
        out = replay(d, x, params)
        np.testing.assert_allclose(out["logits"], 4 * np.tanh(1))
        np.testing.assert_array_equal(out["pick"][..., 0], 0)
        for i, sign in enumerate(x["probe"][128:, 0]):
            np.testing.assert_array_equal(out["pick"][:, :, i, 1], int(sign < 0))
            np.testing.assert_array_equal(out["pick"][:, :, i, 2], int(sign > 0))

    def test_reject_corrupt_training_label_or_bad_parameter(self):
        d, x, params, state, _ = _fixture()
        i = np.flatnonzero(state[0] != x["choice"][0])[0]
        d["train"][0, i] ^= 1
        with self.assertRaises(ValueError):
            replay(d, x, params)
        d["train"][0, i] ^= 1
        params[2, 1, 100] = np.nan
        with self.assertRaises(ValueError):
            replay(d, x, params)
