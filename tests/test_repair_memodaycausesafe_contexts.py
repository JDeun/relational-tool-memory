"""Cautious, unrestricted and partial revision on synthetic paired worlds."""

import unittest

import numpy as np
from rtm_repair_memodaycausesafe_contexts import contexts, intervals
from rtm_repair_memodaytwinnative_score import contrasts


def example():
    rng = np.random.default_rng(964401)
    scores = rng.integers(-1, 2, size=(2, 2, 24, 3, 3, 16, 16)).astype(np.float32)
    routes = rng.integers(3, size=(3, 3, 2, 2, 2, 32), dtype=np.uint8)
    ticks, cause, prior = np.tile(routes, (1, 1, 1, 1, 2, 1))
    diverse = np.tile(rng.random((3, 2, 2, 2, 32)) > 0.5, (1, 1, 1, 2, 1))
    truth = rng.choice([-1, 1], size=(3, 2, 32))
    labels = rng.random((16, 16, 2)) > 0.5
    return scores, ticks, cause, prior, diverse, truth, labels


class CautiousAudit(unittest.TestCase):
    def test_each_event(self):
        scores, ticks, cause, prior, diverse, truth, labels = example()
        expected = np.zeros((2, 2, 2, 3, 5, 3, 16))
        for h, r, twin, site in np.ndindex(3, 2, 2, 32):
            idx = h, r, twin, 1, site
            ctx = site % 16
            answers = labels[ctx, :, int(truth[h, twin, site] < 0)]
            allow = diverse[idx]
            for k in range(5):
                use_source = (allow, True, False, True, allow)[k]
                use_cause = (allow, True, False, allow, True)[k]
                bank = cause[idx] if use_cause else 2
                level = ticks[idx] if use_source else prior[idx]
                for j, arm in enumerate((0, 3, 4)):
                    pred = scores[:, :, arm, bank, level, ctx] > 0
                    expected[:, :, r, j, k, h, ctx] += (pred == answers).sum(-1) / 2
        actual = contexts(scores, ticks, cause, prior, diverse, truth, labels)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual, expected)

    def test_extremes(self):
        args = example()
        args[4].fill(True)
        full = contexts(*args)
        for arm in (1, 3, 4):
            np.testing.assert_array_equal(full[..., 0, :, :], full[..., arm, :, :])
        args[4].fill(False)
        blocked = contexts(*args)
        np.testing.assert_array_equal(blocked[..., 0, :, :], blocked[..., 2, :, :])
        np.testing.assert_array_equal(blocked[..., 1:3, :, :], full[..., 1:3, :, :])

    def test_paired_bootstrap(self):
        counts = contexts(*example())
        bounds = intervals(counts)
        self.assertEqual(bounds.dtype, np.float64)
        _, reference = contrasts(counts)
        np.testing.assert_allclose(bounds, reference[..., 1:, :], rtol=0, atol=1e-12)

    def test_invalid(self):
        args = list(example())
        args[4][0, 1, 0, 3, 2] ^= True
        with self.assertRaises(AssertionError):
            contexts(*args)
        args[4] = args[4].astype(np.uint8)
        with self.assertRaises(ValueError):
            contexts(*args)
        with self.assertRaises(ValueError):
            intervals(np.zeros((2, 2, 2, 3, 4, 5, 16)))
