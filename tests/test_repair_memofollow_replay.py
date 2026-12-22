"""Synthetic shuffled language panels and independent primal ridge checks."""

import unittest

import numpy as np
import rtm_repair_memofollow_en as en
import rtm_repair_memofollow_ko as ko
from rtm_repair_memofollow_replay import replay, validate


def panel():
    rng = np.random.default_rng(809)
    words = np.array(en.TRAIN + ko.TRAIN + en.TEST + ko.TEST).ravel()
    order = np.r_[rng.permutation(128), 128 + rng.permutation(128)]
    kind = order % 8
    code = np.stack([rng.permutation(8) for _ in words])
    qty, main, partner = code // 4, code // 2 % 2, code % 2
    old = rng.integers(2, size=(256, 1, 2))
    bits = np.empty((256, 8, 5), dtype=int)
    bits[:, :, [0, 2]] = old
    bits[..., 1] = old[..., 0] ^ main
    bits[..., 3] = old[..., 1] ^ partner
    bits[..., 4] = qty
    positive = np.stack((qty, main, partner, 1 ^ main ^ partner), axis=1)
    labels = positive[np.arange(256), kind // 2] ^ (kind % 2)[:, None]
    return {
        "conditions": words[order],
        "group": (order % 128) // 8,
        "language": (order % 128) // 64,
        "kind": kind,
        "lane": rng.integers(2, size=256),
        "transport": rng.integers(2, size=256),
        "bits": bits,
        "train": labels[:128],
        "target": labels[128:],
        "steps": np.tile(np.arange(1024), 2).reshape(128, 16),
    }


class FollowReplay(unittest.TestCase):
    def test_reconstructed_labels_and_metadata(self):
        d = panel()
        expected = validate(d)
        self.assertFalse(np.shares_memory(expected, d["target"]))
        np.testing.assert_array_equal(expected.sum(axis=1), 4)
        for name in ("language", "group", "kind", "target", "train", "steps"):
            bad = d[name].copy()
            bad.flat[0] ^= 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                validate({**d, name: bad})
        words = d["conditions"].copy()
        words[[0, 128]] = words[[128, 0]]
        with self.assertRaisesRegex(AssertionError, "site"):
            validate({**d, "conditions": words})

    def test_incomplete_states_and_invalid_inputs(self):
        d = panel()
        for name in ("lane", "transport"):
            bad = d[name].copy()
            bad[150] = 2
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                validate({**d, name: bad})
        bits = d["bits"].copy()
        bits[7, 0, :2] ^= 1
        with self.assertRaisesRegex(ValueError, "previous"):
            validate({**d, "bits": bits})
        bits[7, 0] = bits[7, 1]
        with self.assertRaisesRegex(ValueError, "eight"):
            validate({**d, "bits": bits})

    def test_direct_primal_refits(self):
        d = panel()
        emb = np.random.default_rng(37).normal(size=(256, 9)).astype(np.float32)
        result = replay(emb, d["bits"], d["train"])
        self.assertEqual(result.shape, (256, 4))
        self.assertEqual(result.dtype, np.float64)
        x = emb.astype(float)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        x -= x[:128].mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        kind = d["kind"][:128]
        signs = np.eye(4)[kind // 2] * (1 - 2 * (kind % 2))[:, None]

        def fit(keep):
            design = x[:128][keep]
            return np.linalg.solve(
                design.T @ design + 0.1 * np.eye(9), design.T @ signs[keep]
            )

        full = fit(np.arange(128))
        np.testing.assert_allclose(result[128:], x[128:] @ full, atol=1e-12, rtol=0)
        for i in (0, 13, 49, 127):
            omitted = fit(np.arange(128) != i)
            np.testing.assert_allclose(result[i], x[i] @ omitted, atol=1e-12, rtol=0)

    def test_labels_and_held_out_embeddings_do_not_leak(self):
        d = panel()
        emb = np.random.default_rng(900).normal(size=(256, 6))
        original = replay(emb, d["bits"], d["train"])
        d["train"][3] ^= 1
        changed = replay(emb, d["bits"], d["train"])
        np.testing.assert_array_equal(original[3], changed[3])
        self.assertGreater(np.abs(original[128:] - changed[128:]).max(), 1e-5)
        emb[128:] = 0
        other = replay(emb, d["bits"], d["train"])
        np.testing.assert_array_equal(changed[:128], other[:128])
        emb[:] = 1
        np.testing.assert_array_equal(replay(emb, d["bits"], d["train"]), 0)
