"""Check synthetic crossed notices against a separate primal ridge calculation."""

import unittest

import numpy as np
from rtm_clause_memory_audit import check


def _reference(record, index):
    scores = np.empty((2, 192, 2))
    for i, axis in np.ndindex(192, 2):
        selected = [j for j in range(0, 64, 4) if j // 4 != i // 4]
        pairs = record[index[selected, axis]].astype(float)
        center = pairs.mean(axis=(0, 1))
        memory = pairs - center
        memory /= np.sqrt((memory**2).sum(-1, keepdims=True))
        contrast = memory[:, 0] - memory[:, 1]
        beta = np.linalg.solve(
            contrast.T @ contrast + 0.25 * np.eye(record.shape[1]),
            contrast.T @ np.full(len(selected), 2.0),
        )
        values = []
        for address in index[i, axis]:
            q = record[address] - center
            q = q / np.linalg.norm(q)
            rows = memory @ q
            weight = np.exp(8 * (rows - rows.max()))
            vote = (weight[:, 0].sum() - weight[:, 1].sum()) / weight.sum()
            values.append(np.array([vote, q @ beta]))
        scores[:, i, axis] = values[0] - values[1]
    return scores


class ClauseMemoryAudit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(446)
        self.record = rng.normal(size=(192, 5))
        groups = rng.permutation(192).reshape(48, 2, 2)
        index = []
        for actor, event in groups:
            for a in (actor, actor[::-1]):
                for e in (event, event[::-1]):
                    index.append([a, e])
        self.index = np.array(index)
        self.index[64:] = rng.permutation(self.index[64:])
        self.scores = _reference(self.record, self.index)

    def test_crossed_rows_and_low_rank_design(self):
        actual = check(self.record, self.index, *self.scores)
        self.assertIsInstance(actual, float)
        self.assertLess(actual, 1e-12)
        wide = np.tile(self.record, (1, 4)).astype(np.float32)
        self.assertLess(check(wide, self.index, *_reference(wide, self.index)), 1e-12)
        for axis, reversed_index in ((0, 2), (1, 1)):
            np.testing.assert_allclose(
                self.scores[:, 0, axis], -self.scores[:, reversed_index, axis]
            )
        with self.assertRaises(ValueError):
            check(self.record, self.index, *(0.5 * self.scores))

    def test_no_self_pair_or_holdout_leak(self):
        index = self.index.copy()
        # Reorient only the actor pair for the final training group. Its four
        # held predictions must simply reverse signs without retraining on it.
        index[60:64, 0] = self.index[60:64, 0, ::-1]
        scores = _reference(self.record, index)
        np.testing.assert_allclose(scores[:, 60:64, 0], -self.scores[:, 60:64, 0])
        np.testing.assert_array_equal(scores[:, :, 1], self.scores[:, :, 1])
        self.assertGreater(abs(scores[:, 64:, 0] - self.scores[:, 64:, 0]).max(), 1e-3)
        self.assertLess(check(self.record, index, *scores), 1e-12)
        altered = self.record.copy()
        altered[index[64:].ravel()] *= -18
        new = _reference(altered, index)
        np.testing.assert_array_equal(new[:, :64], scores[:, :64])
        self.assertLess(check(altered, index, *new), 1e-12)

    def test_threshold_and_both_axes(self):
        for which, axis in np.ndindex(2, 2):
            for i in (63, 64, 191):
                changed = self.scores.copy()
                changed[which, i, axis] += 5e-11
                gap = check(self.record, self.index, *changed)
                self.assertAlmostEqual(gap, 5e-11, delta=1e-13)
                changed[which, i, axis] += 6e-11
                with self.assertRaises(ValueError):
                    check(self.record, self.index, *changed)

    def test_invalid_addresses_vectors_and_scores(self):
        e, r = self.scores
        for x, ids, v, w in (
            (self.record[:191], self.index, e, r),
            (self.record, self.index[:, 0], e, r),
            (self.record, self.index.astype(float), e, r),
            (self.record, self.index - 1, e, r),
            (self.record, self.index + 1, e, r),
            (np.ones_like(self.record), self.index, e, r),
            (self.record, self.index, e[:, 0], r),
            (self.record, self.index, e, r.astype(np.float32)),
            (self.record, self.index, np.full_like(e, np.nan), r),
            (np.full_like(self.record, np.inf), self.index, e, r),
        ):
            with self.assertRaises(ValueError):
                check(x, ids, v, w)
