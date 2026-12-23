"""Synthetic exhaustive first-reply branches and restoration checks for R8350."""

import unittest

import numpy as np
from rtm_repair_memostill_slots import verify


def _table():
    result = []
    for state in range(8):
        q, a, b = (state >> 2), (state >> 1) % 2, state % 2
        result.append([1 - q, q, 1 - a, a, 1 - b, b, a ^ b, int(a == b)])
    return np.array(result).T


def _fixture():
    rules = _table()
    rng = np.random.default_rng(8350)
    episode = np.tile(rules.repeat(8, axis=0), (4, 1))
    episode[np.arange(256), np.arange(256) % 8] ^= 1
    scores = rng.standard_normal((256, 3, 8))
    scores[:64, 0] = 0
    scores[64:128, 0] = np.arange(8)
    scores[128:192, 0] = -np.arange(8)
    slots = np.empty((256, 2, 3), int)
    for i, history in enumerate(episode):
        valid = np.isin((history != rules).sum(axis=1), [1, 3])
        first = next(k for k in range(8) if rules[valid, k].sum() == 2)
        order = sorted(range(8), key=lambda rule: (-scores[i, 0, rule], rule))
        for bit in (0, 1):
            remaining = [k for k in order if rules[k, first] == bit]
            inside = [k for k in remaining if valid[k]]
            outside = [k for k in remaining if not valid[k]]
            slots[i, bit] = [*inside, outside[0]]
    logits = rng.standard_normal((256, 2, 3, 8, 2), dtype=np.float32)
    base = rng.standard_normal((256, 8, 2), dtype=np.float32)
    soft = rng.standard_normal((256, 2, 8, 2), dtype=np.float32)
    return episode, scores, slots, logits, base, soft, logits[:, 0, 0].copy()


class StillSlotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = _fixture()

    def test_all_histories_and_both_questions(self):
        z = verify(*self.args)
        self.assertEqual(set(z), {"choice", "follow", "support", "one", "resolved"})
        self.assertEqual(z["one"].dtype, bool)
        rules = _table()
        for i, history in enumerate(self.args[0]):
            support = np.isin((history != rules).sum(axis=1), [1, 3])
            np.testing.assert_array_equal(z["support"][i], support)
            first = z["choice"][i]
            for bit in (0, 1):
                possible = support & (rules[:, first] == bit)
                np.testing.assert_array_equal(z["one"][i, bit], possible)
                next_state = z["follow"][i, bit]
                for reply in (0, 1):
                    (truth,) = np.flatnonzero(
                        possible & (rules[:, next_state] == reply)
                    )
                    self.assertEqual(z["resolved"][i, bit, reply], truth)

    def test_ties_and_nonhybrid_scores(self):
        history, scores, slots, *observations = self.args
        changed = scores.copy()
        changed[:, 1:] *= -10
        verify(history, changed, slots, *observations)
        swapped = slots.copy()
        swapped[0, 0, :2] = swapped[0, 0, 1::-1]
        with self.assertRaises(AssertionError):
            verify(history, changed, swapped, *observations)
        higher = slots[0, 0, 1]
        changed[0, 0, higher] = 1e-14
        with self.assertRaises(AssertionError):
            verify(history, changed, slots, *observations)
        verify(history, changed, swapped, *observations)

    def test_tampered_slots_including_counterfactual_and_complement(self):
        for bit, path in np.ndindex(2, 3):
            data = list(self.args)
            data[2] = data[2].copy()
            data[2][233, bit, path] ^= 1
            with self.assertRaises(AssertionError):
                verify(*data)

    def test_exact_restoration_finiteness_and_shapes(self):
        data = list(self.args)
        data[6] = np.nextafter(data[6], np.float32(np.inf))
        with self.assertRaises(AssertionError):
            verify(*data)
        for key in (1, 3, 4, 5, 6):
            data = list(self.args)
            data[key] = data[key].copy()
            data[key].flat[-1] = np.nan
            with self.assertRaises(ValueError):
                verify(*data)
        for key in range(len(self.args)):
            data = list(self.args)
            data[key] = data[key][:-1]
            with self.assertRaises(ValueError):
                verify(*data)
        data = list(self.args)
        data[0] = data[0].copy()
        data[0][0] = _table()[0]
        with self.assertRaises(ValueError):
            verify(*data)
