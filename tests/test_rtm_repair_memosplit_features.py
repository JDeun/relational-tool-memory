"""Synthetic tests of signed evidence and family exclusion for R8215."""

import unittest

import numpy as np
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memosplit_features import evidence, replay


def fixture():
    rng = np.random.default_rng(209)
    group, rule = divmod(rng.permutation(128), 8)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    q, m, p = state // 4, state // 2 % 2, state % 2
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ m, b, b ^ p, q), axis=-1).astype(np.uint8)
    basis = np.stack((q, m, p, m == p), axis=2)
    train = basis[np.arange(128), :, rule // 2] ^ (rule[:, None] % 2 == 0)
    emb = rng.normal(size=(256, 24)).astype(np.float32)
    emb[128:] = emb[:128]
    return emb, bits, train.astype(np.uint8), group, state, rule, basis


class SplitTest(unittest.TestCase):
    def test_replay_diagnostic_and_axis_sign_order(self):
        emb, bits, train, group, state, rule, basis = fixture()
        original = beliefs(emb, bits, train)
        x = evidence(emb, bits, train, group)
        y = replay(emb, bits, train, group)
        for key, shape in {
            "peak": (256, 4, 2),
            "choice": (256,),
            "probe": (256, 4),
            "reply": (128,),
            "states": (128, 8),
        }.items():
            self.assertEqual(x[key].shape, shape)
            dtype = np.int64 if key in ("choice", "states") else np.float64
            for z in (x, y):
                self.assertEqual(z[key].dtype, dtype)
            np.testing.assert_allclose(x[key], y[key], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(x["choice"][128:], original["choice"])
        np.testing.assert_array_equal(x["states"], original["states"])
        np.testing.assert_array_equal(x["states"], state[128:])
        rows = np.argmax(state == x["choice"][:, None], axis=1)
        np.testing.assert_array_equal(x["probe"], 2 * basis[np.arange(256), rows] - 1)
        np.testing.assert_array_equal(
            x["reply"], 2.0 * train[np.arange(128), rows[:128]] - 1
        )
        peaks = x["peak"].reshape(256, 8)
        np.testing.assert_array_equal(peaks[128:].argmax(axis=1), rule)
        np.testing.assert_allclose(peaks[128:].max(axis=1), 1)
        self.assertTrue((peaks[:128].max(axis=1) < 1).all())

    def test_excluded_labels_only_change_their_own_reply(self):
        emb, bits, train, group = fixture()[:4]
        held = group == 12
        changed = train.copy()
        changed[held] ^= 1
        for solve in (evidence, replay):
            x = solve(emb, bits, train, group)
            y = solve(emb, bits, changed, group)
            for key in ("peak", "choice", "probe"):
                np.testing.assert_array_equal(x[key][:128][held], y[key][:128][held])
            np.testing.assert_array_equal(x["reply"][held], -y["reply"][held])
            self.assertFalse(
                np.array_equal(x["peak"][128:][held], y["peak"][128:][held])
            )

    def test_permuted_situations_and_evaluation_isolation(self):
        emb, bits, train, group = fixture()[:4]
        for solve in (evidence, replay):
            x = solve(emb, bits, train, group)
            y = solve(emb, bits[:, ::-1], train[:, ::-1], group)
            for key, value in x.items():
                expected = value[:, ::-1] if key == "states" else value
                np.testing.assert_array_equal(y[key], expected)
            changed = emb.copy()
            changed[-1] = 0
            z = solve(changed, bits, train, group)
            for key in ("peak", "choice", "probe"):
                np.testing.assert_array_equal(z[key][:-1], x[key][:-1])
            np.testing.assert_array_equal(z["reply"], x["reply"])

    def test_exact_tie_and_invalid_inputs(self):
        emb, bits, train, group = fixture()[:4]
        for solve in (evidence, replay):
            z = solve(np.zeros_like(emb), bits, train, group)
            np.testing.assert_array_equal(z["peak"], 0)
            np.testing.assert_array_equal(z["choice"], 0)
            np.testing.assert_array_equal(z["probe"][0], [-1, -1, -1, 1])
            with self.assertRaisesRegex(ValueError, "train"):
                solve(emb, bits, np.tile(train, (2, 1)), group)
            with self.assertRaisesRegex(ValueError, "rule"):
                solve(emb, bits, np.zeros_like(train), group)
            bad = bits.copy()
            bad[-1, 1] = bad[-1, 0]
            with self.assertRaises(ValueError):
                solve(emb, bad, train, group)
