"""R7350. Synthetic inspection mismatches and conditional correction decisions."""

import unittest

import numpy as np
from rtm_repair_ruletrust_check import _direction, _flip, verify
from test_repair_ruleprobe_verify_programs import _fixture


def _expected(n, b, s):
    p = np.repeat([0.25, 0.5, 0.7, 0.95], 3)
    e = np.tile([0.05, 0.20, 0.35], 4)
    w = (1 - p) / 3
    disagree = p * e + w * (1 - e)
    agree = 1 - disagree - 2 * w
    likelihood = agree ** (n - b - s) * disagree**b * (2 * w) ** s
    return np.average(w * (1 - e) - p * e, weights=likelihood) > 1e-12


def _sample():
    d = _fixture()
    d["observed"][1, 2] = d["observed"][1, 2, ::-1]
    d["observed"][14:, 2] = "unknown"
    bins = [(b, s) for b in range(16) for s in range(16 - b)]
    np.random.default_rng(7350).shuffle(bins)
    category = np.full((16, 4, 2), 3, np.int8)
    aligned = np.empty_like(category)
    state = np.full((16, 4, 2, 136, 4), -1, np.int8)
    for slot, w, bit in np.ndindex(16, 4, 2):
        probe = bit ^ (slot == 1)
        if slot < 14:
            category[slot, w, bit] = 2 if w > 1 else w ^ probe
        aligned[slot, w, bit] = probe if slot < 14 else w
    for i, (b, s) in enumerate(bins):
        if b + s <= 14:
            state[14:, :, :, i] = np.arange(4)[:, None, None]
        if b + s <= 13:
            change = _expected(13, b, s)
            for slot, w, bit in np.ndindex(14, 4, 2):
                new = aligned[slot, w, bit]
                state[slot, w, bit, i] = (
                    new if w > 1 or change else w,
                    new if w > 1 else w,
                    new,
                    w,
                )
    return d, {
        "bins": np.array(bins),
        "state": state,
        "category": category,
        "aligned": aligned,
    }


class RuleTrustCheck(unittest.TestCase):
    def test_exact_decision_against_normalized_float_posterior(self):
        for n in range(16):
            for b in range(n + 1):
                for s in range(n + 1 - b):
                    self.assertEqual(_flip(n - b - s, b, s), _expected(n, b, s))
        self.assertFalse(_flip(15, 0, 0))
        self.assertTrue(_flip(0, 0, 15))

    def test_ambiguous_direction_preserves_archive(self):
        pair = (0, 1, (1, -1))
        self.assertEqual(_direction([pair, pair], ["a", "b"], ("a", "b")), 3)
        self.assertIsNone(_direction([pair], ["a", "b"], ("b", "a")))
        self.assertIsNone(
            _direction([pair, (2, 1, (1, 1))], ["a", "b", "a"], ("a", "b"))
        )

    def test_reversed_and_unexplained_probes_without_query_data(self):
        d, f = _sample()
        for key in ("example", "score", "index"):
            del d[key]
        self.assertIsNone(verify(d, f))
        # Invalid bins for slot zero were filled with a sentinel. A valid
        # bin in an unsupported slot still requires unchanged labels.
        row = np.where(f["bins"].sum(1) == 14)[0][0]
        f["state"][15, 1, 0, row, 0] = 0
        with self.assertRaises(AssertionError):
            verify(d, f)

    def test_rejects_changed_labels_counts_and_policies(self):
        d, f = _sample()
        for key in ("category", "aligned"):
            bad = f[key].copy()
            bad.flat[0] ^= 1
            with self.assertRaises(AssertionError):
                verify(d, {**f, key: bad})
        row = np.flatnonzero(f["bins"].sum(1) == 13)[0]
        for policy in range(4):
            bad = f["state"].copy()
            bad[0, 2, 1, row, policy] ^= 1
            with self.assertRaises(AssertionError):
                verify(d, {**f, "state": bad})
        f["bins"][0] = f["bins"][1]
        with self.assertRaises(ValueError):
            verify(d, f)
