"""Synthetic checks for trust quantization, changed answers and reachable gain."""

import unittest

import numpy as np
from rtm_repair_memodaycopyreach_policy import assign
from rtm_repair_memodaycopyreach_score import summarize

eq = np.testing.assert_array_equal


class CopyReach(unittest.TestCase):
    def test_left_orientation_and_even_ties(self):
        old = np.tile([1, -1], (3, 16))
        old[1] *= -1
        rng = np.random.default_rng(9474)
        probability = rng.integers(17, size=(3, 5, 2, 4, 6, 32)) / 16
        probability[:, 0, 0, 0, 0] = np.repeat(np.arange(1, 16, 2) / 16, 4)
        tick = assign(probability, old)
        self.assertEqual(tick.dtype, np.uint8)
        self.assertEqual(tick.shape, probability.shape)
        eq(tick[0, 0, 0, 0, 0, 1::4], [0, 2, 2, 4, 4, 6, 6, 8])
        eq(tick[1, 0, 0, 0, 0, 1::4], [8, 6, 6, 4, 4, 2, 2, 0])
        for history, site in np.ndindex(3, 32):
            row = probability[history, ..., site]
            want = [
                round(8 * (1 - p if old[history, site] > 0 else p)) for p in row.flat
            ]
            eq(tick[history, ..., site].ravel(), want)

    def test_reject_invalid_probabilities_and_prior(self):
        old = np.ones((1, 32))
        p = np.zeros((1, 5, 2, 4, 6, 32))
        for bad in (-0.1, 1.001, np.nan, np.inf):
            p[0, 4, 1, 3, 5, 31] = bad
            with self.assertRaises(ValueError):
                assign(p, old)
        p.fill(0.5)
        old[0, 8] = 0
        with self.assertRaises(ValueError):
            assign(p, old)

    def test_shared_tick_can_switch_two_answers_without_gaining_a_hit(self):
        # In context 0 both items switch together, but only one should be Yes.
        # Optimizing each item separately would incorrectly report 512.
        positive = np.zeros((9, 16, 16), bool)
        positive[1:, 0, :2] = True
        labels = np.zeros((16, 16, 2), bool)
        labels[0, 0] = True
        side = np.zeros((2, 1, 2, 32), int)
        tick = np.zeros((2, 5, 2, 6, 32), np.uint8)
        tick[..., 0, 0] = 1
        tick[..., 1, [0, 16]] = 8
        tick[..., 2, 5] = 7
        hits, changes, main, best, potential = summarize(positive, labels, tick, side)
        eq(hits, 510)
        eq(changes, np.tile([2, 4, 0, 0, 0, 0], (5, 1)))
        eq(main.sum(-1), 510)
        self.assertEqual(best, 510)
        self.assertEqual(potential, 4)

    def test_reference_by_address_and_signed_gain(self):
        rng = np.random.default_rng(9475)
        positive = rng.integers(2, size=(9, 16, 16)).astype(bool)
        labels = rng.integers(2, size=(16, 16, 2))
        side = rng.integers(2, size=(3, 1, 2, 32))
        tick = rng.integers(9, size=(3, 5, 2, 6, 32), dtype=np.uint8)
        hits, changes, main, best, potential = summarize(positive, labels, tick, side)
        self.assertEqual(hits.shape, (5, 6))
        self.assertEqual(main.shape, (3, 6, 16))

        # Use actual per-item predictions, counting both institutions in each
        # context. The sixth reader is always the reference for answer changes.
        totals = np.zeros((3, 5, 2, 6, 16), int)
        changed = np.zeros((5, 6), int)
        oracle = 0
        for i, w, twin, address in np.ndindex(3, 5, 2, 32):
            ctx = address % 16
            choices = tick[i, w, twin, :, address]
            predicted = positive[choices, ctx]
            target = labels[ctx, :, side[i, 0, twin, address]]
            totals[i, w, twin, :, ctx] += (predicted == target).sum(1)
            changed[w] += (predicted != predicted[5]).sum(1)
            oracle += max(np.count_nonzero(row == target) for row in positive[:, ctx])
        eq(hits, totals.sum(-1).mean((0, 2)))
        eq(changes, changed / 6)
        eq(main, totals[:, [0, 0, 0, 1]].mean((1, 2)))
        self.assertEqual(best, oracle / 30)
        movable = sum(
            len(set(positive[:, address % 16, item])) > 1
            for address, item in np.ndindex(32, 16)
        )
        self.assertEqual(potential, movable)

        diff = totals[:, :, :, 5:6] - totals
        expected = (3 * diff[:, 0].sum() + diff[:, 1].sum()) / (4 * 3 * 2)
        gain = (main[:, 5:6] - main).sum(-1).mean(0)
        self.assertEqual(gain[5], 0)
        self.assertAlmostEqual(gain.sum(), expected)
        np.testing.assert_allclose(
            gain, (3 * diff[:, 0] + diff[:, 1]).sum((0, 1, 3)) / 24, rtol=0, atol=1e-12
        )
