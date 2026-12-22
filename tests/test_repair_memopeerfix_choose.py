"""Synthetic peer votes with shuffled display states and corrupted nearest records."""

import unittest

import numpy as np
from rtm_repair_memopeerfix_choose import choose


def _cases():
    rng = np.random.default_rng(46739)
    state = np.array([rng.permutation(8) for _ in range(256)])
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ ((state >> 1) & 1), b, b ^ (state & 1), state >> 2), -1)
    return bits, state


class PeerFixTest(unittest.TestCase):
    def test_independent_peer_enumeration(self):
        bits, state = _cases()
        rng = np.random.default_rng(718)
        emb = rng.normal(size=(256, 9)).astype(np.float32)
        s = np.arange(8)
        axes = np.array([s >> 2, (s >> 1) & 1, s & 1, (s >> 1 ^ s) & 1])
        profiles = np.tile(np.concatenate((axes, 1 - axes)), (16, 1))
        train = np.take_along_axis(profiles, state[:128], axis=1)
        out = choose(emb, bits, train)
        self.assertEqual(out["index"].dtype, np.int64)
        self.assertEqual(out["support"].dtype, np.float64)
        self.assertEqual(out["permit"].dtype, np.bool_)
        v = emb.astype(float)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v -= v[:128].mean(0)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        expected = np.zeros((2, 128, 2))
        for i, query in enumerate(v[128:]):
            sim = v[:128] @ query
            nearest = int(np.argmax(sim))
            self.assertEqual(out["index"][i], nearest)
            peak = np.delete(sim, nearest).max()
            for j in range(128):
                if j == nearest:
                    continue
                errors = np.count_nonzero(profiles[nearest] != profiles[j])
                if errors in (0, 8):
                    weight = np.exp(16 * (sim[j] - peak))
                    expected[0, i, errors // 8] += weight
                    expected[1, i, 1 - errors // 8] += weight
        np.testing.assert_allclose(out["support"], expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(
            out["permit"], expected[..., 1] > expected[..., 0] + 1e-12
        )

    def test_scale_excludes_nearest_and_only_full_profiles_vote(self):
        bits, state = _cases()
        emb = np.zeros((256, 2))
        emb[:2, 0] = [1, -1]
        emb[128:, 0] = 1
        train = state[:128] & 1
        train[0] = state[0] >> 2
        train[1] = state[1] >> 2
        train[2] = 1 - (state[2] >> 2)
        out = choose(emb, bits, train)
        np.testing.assert_array_equal(out["index"], 0)
        np.testing.assert_allclose(out["support"][0, :, 0], np.exp(-16))
        np.testing.assert_array_equal(out["support"][0, :, 1], 1)
        np.testing.assert_array_equal(out["permit"][0], True)
        np.testing.assert_array_equal(out["permit"][1], False)
        train[0] ^= 1
        flipped = choose(emb, bits, train)
        for key in ("support", "permit"):
            np.testing.assert_array_equal(flipped[key], out[key][::-1])

    def test_near_tie_uses_first_and_equal_votes_hold(self):
        bits, state = _cases()
        emb = np.zeros((256, 2))
        emb[0] = [1, 1e-6]
        emb[1] = [1, 0]
        emb[2:4] = -emb[:2]
        emb[128:, 0] = 1
        train = state[:128] & 1
        train[0] = state[0] >> 2
        train[4] = state[4] >> 2
        train[5] = 1 - (state[5] >> 2)
        out = choose(emb, bits, train)
        np.testing.assert_array_equal(out["index"], 0)
        np.testing.assert_array_equal(out["permit"], False)
        np.testing.assert_allclose(out["support"], np.exp(-16))
        emb[0, 1] = 2e-6
        emb[2] = -emb[0]
        np.testing.assert_array_equal(choose(emb, bits, train)["index"], 1)

    def test_bad_inputs(self):
        bits, state = _cases()
        train = state[:128] & 1
        emb = np.zeros((256, 2))
        for bad in (emb[:128], emb[:, :0], emb.astype(int), emb + np.inf):
            with self.assertRaises(ValueError):
                choose(bad, bits, train)
        with self.assertRaises(ValueError):
            choose(emb, bits * 0, train)
        with self.assertRaises(ValueError):
            choose(emb, bits, train + 1)
