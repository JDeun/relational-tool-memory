"""Synthetic policies for the R6141–47 sequential observation audit."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_vote_audit import verify


def cases(shared=False):
    sources = np.array([0, 0, 1] if shared else [0, 1, 2])
    bits = np.array(list(product((False, True), repeat=len(set(sources)))))[:, sources]
    trace = np.full(bits.shape, -1, dtype=np.int8)
    prob = np.full(len(bits), 0.5)
    return sources, bits, trace, prob


class RepairVoteAuditTest(unittest.TestCase):
    def test_adaptive_reordered_paths(self):
        s, b, t, p = cases()
        t[:, 0] = 2
        t[:, 1] = np.where(b[:, 2], 1, 0)
        for i, row in enumerate(b):
            if row[t[i, 1]] != row[2]:
                t[i, 2] = 1 - t[i, 1]
            p[i] = 0.8 if row.sum() >= 2 else 0.2
        order = [5, 4, 1, 7, 2, 3, 6, 0]
        self.assertIsNone(verify(s, b[order], t[order], p[order]))

    def test_no_purchase_and_shared_source_separate_checks(self):
        s, b, t, p = cases(shared=True)
        self.assertIsNone(verify(s, b, t, p))
        t[:] = [1, 0, 2]
        self.assertIsNone(verify(s, b, t, b[:, 0].astype(float)))
        t[:] = [1, 1, 2]
        with self.assertRaises(ValueError):
            verify(s, b, t, p)

    def test_unobserved_action_and_stop_leak(self):
        s, b, t, p = cases()
        t[:, 0] = b[:, 2]
        with self.assertRaises(ValueError):
            verify(s, b, t, p)
        t[:, 0] = 1
        t[b[:, 0], 1] = 0
        with self.assertRaises(ValueError):
            verify(s, b, t, p)

    def test_impossible_when_reliable_paths_still_checked(self):
        s, b, t, p = cases()
        t[:, :2] = [0, 1]
        conflict = b[:, 0] != b[:, 1]
        hidden = conflict & b[:, 2]
        t[hidden, 2] = 2
        with self.assertRaises(ValueError):
            verify(s, b, t, p)
        t[:, 2] = -1
        p[hidden] = np.nextafter(0.5, 1.0)
        with self.assertRaises(ValueError):
            verify(s, b, t, p)

    def test_no_purchase_probability_and_duplicate_source_leak(self):
        s, b, t, p = cases(shared=True)
        p[:] = b[:, 2]
        with self.assertRaises(ValueError):
            verify(s, b, t, p)
        t[:, :2] = [0, 1]
        with self.assertRaises(ValueError):
            verify(s, b, t, p)

    def test_malformed_trace(self):
        s, b, t, p = cases()
        for path in ([2, -1, 0], [-1, 0, -1], [2, 0, 2], [3, -1, -1], [0, -2, -1]):
            t[:] = path
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(s, b, t, p)

    def test_missing_or_inconsistent_source_combinations(self):
        for shared in (False, True):
            s, b, t, p = cases(shared)
            with self.assertRaises(ValueError):
                verify(s, b[:-1], t[:-1], p[:-1])
            b[-1] = b[0]
            with self.assertRaises(ValueError):
                verify(s, b, t, p)
        s, b, t, p = cases(shared=True)
        b[0, 1] = True
        with self.assertRaises(ValueError):
            verify(s, b, t, p)

    def test_contract(self):
        s, b, t, p = cases()
        for args in (
            ([0, 1, 0], b, t, p),
            (s.astype(float), b, t, p),
            (s, b.astype(int), t, p),
            (s, b, t[:, :2], p),
            (s, b, t.astype(float), p),
            (s, b, t, p[:, None]),
            (s, b, t, p.astype(int)),
            (s, b, t, np.full_like(p, np.nan)),
            (s, b, t, p + 1),
        ):
            with self.assertRaises(ValueError):
                verify(*args)
