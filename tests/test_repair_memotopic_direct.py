"""Synthetic checks for order-invariant, northern-only service matching."""

import unittest

import numpy as np
from rtm_repair_memotopic_direct import BEST, NAMES, predict


def synthetic():
    i = np.arange(512)
    kind = i % 4
    preferred = (i // 4) % 2
    past = (i // 8) % 2
    reversal = (i // 16) % 2
    prev0 = (i // 32) % 2
    prev1 = (i // 64) % 2
    related = (i // 128) % 2
    keys = np.column_stack(
        (
            past,
            kind != 0,
            kind != 1,
            preferred,
            prev0,
            prev0 ^ reversal,
            prev1,
            prev1 ^ (1 - reversal),
        )
    )
    target = np.column_stack(
        (
            preferred ^ (kind == 1),
            np.where(kind < 2, 8, 6 + (past ^ reversal ^ related)),
        )
    )
    sim = np.zeros((len(i), 2, 6))
    sim[i, related] = np.array([0.9, 0.05, 0.02, 0.3, 0.2, 0.7])
    return sim, keys, target


class ServiceMatch(unittest.TestCase):
    def test_clear_and_ambiguous_decisions(self):
        sim, keys, target = synthetic()
        out = predict(sim, keys, target[:256])
        self.assertEqual(out.shape, (256, len(NAMES), 2))
        self.assertEqual(out.dtype.kind, "i")
        self.assertEqual(NAMES[BEST], "ridge")
        np.testing.assert_array_equal(
            out, np.broadcast_to(target[256:, None, :], out.shape)
        )
        # Perturb all easy rows' cosines and valid labels. They supply no
        # service choice and cannot change how ambiguous requests are fit.
        clear = (np.arange(512) % 4) < 2
        sim[clear] = sim[clear, ::-1]
        labels = target[:256].copy()
        labels[clear[:256], 1] = 1
        np.testing.assert_array_equal(predict(sim, keys, labels), out)

    def test_arbitrary_record_swaps_and_ties(self):
        sim, keys, target = synthetic()
        sim[::3, :, 1] = 0
        sim[2::7] = 0
        sim[1::5, :, 3] = sim[1::5, ::-1, 3]
        before = predict(sim, keys, target[:256])
        rows = np.flatnonzero(np.arange(len(keys)) % 5 < 3)
        sim[rows] = sim[rows, ::-1]
        keys[rows, 4:] = keys[rows, 4:][:, [2, 3, 0, 1]]
        np.testing.assert_array_equal(predict(sim, keys, target[:256]), before)
        ties = np.arange(256, 512)
        mask = (ties % 7 == 2) & (ties % 4 >= 2)
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(before[mask, :, 1], 6)

    def test_selection_and_learned_orientation(self):
        sim, keys, target = synthetic()
        sim[:, :, 1:] = sim[:, ::-1, 1:]
        out = predict(sim, keys, target[:256])
        np.testing.assert_array_equal(out[:, NAMES.index("trainBest")], out[:, 0])
        np.testing.assert_array_equal(out[:, BEST], target[256:])
        np.testing.assert_array_equal(out[:, NAMES.index("scaledMean")], out[:, 1])
        # Counterfactual northern labels leave every similarity readout fixed.
        alternate = target[:256].copy()
        ambiguous = (np.arange(256) % 4) >= 2
        alternate[ambiguous, 1] = 13 - alternate[ambiguous, 1]
        flipped = predict(sim, keys, alternate)
        np.testing.assert_array_equal(flipped[:, :6], out[:, :6])
        np.testing.assert_array_equal(flipped[:, NAMES.index("trainBest")], out[:, 1])
        np.testing.assert_array_equal(flipped[:, BEST], out[:, 1])

    def test_other_heldout_rows_cannot_change_fit(self):
        sim, keys, target = synthetic()
        # One channel dominates in raw units. Northern scaling must leave the
        # other five channels in the majority even under extreme south shifts.
        sim[258, :, 0] = sim[258, ::-1, 0]
        sim[258, :, 1:] *= 0.3
        result = predict(sim, keys, target[:256])
        np.testing.assert_array_equal(result[2, NAMES.index("scaledMean")], target[258])
        sim[259:] = 0
        sim[259:, 0, 1:] = 1
        sim[259:, 1, 1:] = -1
        np.testing.assert_array_equal(predict(sim, keys, target[:256])[:3], result[:3])
        perm = np.arange(256)[::-1]
        np.testing.assert_array_equal(
            predict(
                np.concatenate([sim[perm], sim[256:]]),
                np.concatenate([keys[perm], keys[256:]]),
                target[perm],
            )[:3],
            result[:3],
        )

    def test_invalid_inputs(self):
        sim, keys, target = synthetic()
        train = target[:256]
        for args in (
            (sim[:, :, :5], keys, train),
            (sim, keys[:, :7], train),
            (sim, keys, target),
            (sim, keys, train[:2]),
            (sim, keys, train.astype(float)),
        ):
            with self.assertRaises(ValueError):
                predict(*args)
        for source, index, value in (
            (sim, (0, 0, 0), np.nan),
            (sim, (0, 1, 1), 1.5),
            (keys, (3, 0), 2),
            (keys, (300, 7), 1 - keys[300, 7]),
            (train, (2, 1), 8),
        ):
            old = source[index]
            source[index] = value
            with self.assertRaises(ValueError):
                predict(sim, keys, train)
            source[index] = old
