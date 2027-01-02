"""Synthetic checks of isolated memory inversions and the unchanged probe."""

import unittest

import numpy as np
from rtm_repair_memodispute_direct import direct
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memofollow_features import basis
from rtm_repair_memosplit_features import evidence
from rtm_repair_memostaleone_replay import replay


def fixture():
    rng = np.random.default_rng(148)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    q, m, p = state // 4, (state // 2) % 2, state % 2
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ m, b, b ^ p, q), axis=-1).astype(np.uint8)
    rule = np.arange(128) % 8
    train = np.stack((q, m, p, m == p), axis=1)[np.arange(128), rule // 2] ^ (
        rule[:, None] % 2 == 0
    )
    source = np.resize([0, 3, 6], 128)
    emb = rng.normal(size=(256, 21))
    emb[128:] = emb[source]
    choice = np.arange(128) % 8
    return emb, bits, train, choice


class StaleReplayTest(unittest.TestCase):
    def test_isolated_flips_held_probe_and_both_responses(self):
        emb, bits, train, choice = fixture()
        original = train.copy()
        z = replay(emb, bits, train, choice)
        np.testing.assert_array_equal(train, original)
        np.testing.assert_array_equal(z["index"], np.resize([0, 3, 6], 128))
        self.assertEqual(z["index"].dtype, np.int64)
        self.assertEqual(z["peak"].shape, (128, 4, 2))
        self.assertEqual(z["direct"].shape, (128, 2, 8, 24))
        for record in (0, 3, 6):
            rows = z["index"] == record
            changed = train.copy()
            changed[record] ^= 1
            public = evidence(emb, bits, changed, np.repeat(np.arange(16), 8))
            np.testing.assert_allclose(
                z["peak"][rows], public["peak"][128:][rows], atol=1e-12
            )
            np.testing.assert_array_equal(
                z["peak"][rows].reshape(-1, 8).argmax(axis=-1), record ^ 1
            )
            self.assertTrue((public["choice"][128:][rows] != choice[rows]).any())
            # Independently force the original probe on the altered prior.
            signed = 2.0 * changed - 1
            profiles = (signed[..., None] * basis(bits)[:128]).mean(axis=1)
            states = (
                4 * bits[..., 4]
                + 2 * (bits[..., 0] ^ bits[..., 1])
                + (bits[..., 2] ^ bits[..., 3])
            )
            column = (states[:128, None, :] == choice[None, :, None]).argmax(axis=-1)
            answer = changed[np.arange(128)[:, None], column].T
            prior = beliefs(emb, bits, changed)["weights"][:, 0]
            masses = np.stack(
                (prior, prior * (answer == 0), prior * (answer == 1)), axis=1
            )
            weights = masses / masses.sum(axis=2, keepdims=True)
            expected = direct(emb, bits, changed, choice, weights @ profiles)
            np.testing.assert_allclose(
                z["direct"][rows], expected[rows], atol=1e-11, rtol=0
            )
            np.testing.assert_array_equal(z["direct"][rows] > 0, expected[rows] > 0)

    def test_first_tie_and_zero_vector(self):
        emb, bits, train, choice = fixture()
        emb[1] = emb[0]
        emb[2] = 0
        emb[128:] = emb[0]
        emb[-1] = 0
        z = replay(emb, bits, train, choice)
        self.assertEqual(z["index"][0], 0)
        self.assertTrue(np.isfinite(z["peak"]).all())
        self.assertTrue(np.isfinite(z["direct"]).all())
        for record in np.unique(z["index"]):
            changed = train.copy()
            changed[record] ^= 1
            rows = z["index"] == record
            expected = direct(emb, bits, changed, choice, np.zeros((128, 3, 4)))
            np.testing.assert_allclose(
                z["direct"][rows, ..., 1:], expected[rows, ..., 1:], atol=1e-11, rtol=0
            )

    def test_bad_choice_unknown_rule_or_state(self):
        emb, bits, train, choice = fixture()
        with self.assertRaisesRegex(ValueError, "choice"):
            replay(emb, bits, train, choice + 1)
        with self.assertRaisesRegex(ValueError, "rule"):
            replay(emb, bits, np.zeros_like(train), choice)
        bits[-1, 0] = bits[-1, 1]
        with self.assertRaisesRegex(ValueError, "states"):
            replay(emb, bits, train, choice)
