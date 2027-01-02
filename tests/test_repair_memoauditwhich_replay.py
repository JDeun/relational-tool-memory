"""No-current-report controls under one isolated record reversal per request."""

import unittest

import numpy as np
from rtm_repair_memoauditwhich_policy import prepare
from rtm_repair_memoauditwhich_replay import replay


def _fixture():
    rng = np.random.default_rng(834)
    order = np.stack([rng.permutation(8) for _ in range(256)])
    q, main, partner = order // 4, order // 2 % 2, order % 2
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ main, b, b ^ partner, q), axis=2)
    candidates = np.stack(
        [
            q,
            1 - q,
            main,
            1 - main,
            partner,
            1 - partner,
            main == partner,
            main != partner,
        ],
        axis=1,
    )
    labels = np.arange(128) % 8
    train = candidates[np.arange(128), labels]
    emb = rng.normal(size=(256, 37))
    records = np.resize([0, 9, 56, 94, 127], 128)
    emb[128:] = emb[records] + rng.normal(size=(128, 37)) * 0.25
    return emb, bits, train, rng.integers(8, size=128), records


class AuditWhichReplayTest(unittest.TestCase):
    def test_frozen_order_and_primary_agreement(self):
        emb, bits, train, choice, records = _fixture()
        original = train.copy()
        z = replay(emb, bits, train, choice)
        self.assertEqual(z["past"].shape, (2, 128, 8, 24))
        self.assertEqual(z["past"].dtype, np.bool_)
        self.assertEqual(z["index"].dtype, np.int64)
        self.assertEqual(z["gap"].dtype, np.float64)
        np.testing.assert_array_equal(z["index"], records)
        np.testing.assert_array_equal(original, train)
        gap, stored, clean, flipped = prepare(
            {"bits": bits, "train": train}, emb, records, choice
        )
        np.testing.assert_allclose(z["gap"], gap, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(z["stored"], np.stack((stored, ~stored)))
        np.testing.assert_array_equal(z["past"], np.stack((clean, flipped)))
        # The response lookup changes with the queried state. It must not
        # enter any unqueried reader, even under a forced record reversal.
        other = replay(emb, bits, train, (choice + 1) % 8)
        np.testing.assert_array_equal(other["past"], z["past"])
        self.assertTrue((other["stored"] != z["stored"]).any())

    def test_first_tied_record_and_zero_vector(self):
        emb, bits, train, choice, _ = _fixture()
        emb[1] = emb[0]
        emb[4] = 0
        emb[128:] = emb[1]
        emb[-1] = 0
        z = replay(emb, bits, train, choice)
        np.testing.assert_array_equal(z["index"][:-1], 0)
        np.testing.assert_allclose(z["gap"][:-1], 0, atol=1e-12)
        np.testing.assert_array_equal(z["stored"][0, :-1], choice[:-1] >= 4)
        np.testing.assert_array_equal(z["past"][0, :-1, :, 1], bits[128:-1, :, 4])
        np.testing.assert_array_equal(z["past"][1, :, :, 1], ~z["past"][0, :, :, 1])
        _, _, clean, flipped = prepare(
            {"bits": bits, "train": train}, emb, z["index"], choice
        )
        np.testing.assert_array_equal(z["past"], np.stack((clean, flipped)))

    def test_exact_gap_and_probe_for_each_record(self):
        _, bits, train, choice, _ = _fixture()
        emb = np.vstack((np.eye(128), np.eye(128)))
        z = replay(emb, bits, train, choice)
        np.testing.assert_array_equal(z["index"], np.arange(128))
        np.testing.assert_allclose(z["gap"], 16 * (1 + 1 / 127), atol=1e-12, rtol=0)
        for i in range(128):
            a, b, c, d, q = bits[i].T
            row = np.flatnonzero(4 * q + 2 * (a != b) + (c != d) == choice[i]).item()
            self.assertEqual(z["stored"][0, i], bool(train[i, row]))
            self.assertNotEqual(z["stored"][1, i], bool(train[i, row]))

    def test_invalid_inputs(self):
        emb, bits, train, choice, _ = _fixture()
        with self.assertRaises(ValueError):
            replay(emb, bits, train, choice + 8)
        with self.assertRaises(ValueError):
            replay(emb, bits, np.zeros_like(train), choice)
        emb[0, 0] = np.nan
        with self.assertRaises(ValueError):
            replay(emb, bits, train, choice)
