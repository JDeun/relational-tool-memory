"""R1504. Check prefix causality, revision and a single application of the delivery likelihood."""

import unittest

import numpy as np
import rtm_trust_receipt_adaptive as study


class TestAdaptive(unittest.TestCase):
    def test_analytic(self):
        r = np.array([0.5, 0.75, 0.01])
        np.testing.assert_allclose(study.weight(r, 0.1), [0.8, 6 / 7, 0.008 / 0.108])
        np.testing.assert_array_equal(study.weight(r, 0.5), np.zeros_like(r))
        np.testing.assert_array_equal(study.weight(r, 0), np.ones_like(r))

    def test_history(self):
        # A retained record whose predicted relevance drops then returns.
        r = np.array([0.9, 0.9, 0.9, 0.001, 0.7, 0.7])[None, :]
        raw = {"mass": np.stack([(1 - r) / 2, r / 2, (1 - r) / 2, r / 2], axis=2)}
        f = np.tile(np.array([0.2, 0.8, 0.4, 0.9]), (1, 6, 1))
        base, c, _ = study.trial.plan.split(raw["mass"], f)
        raw.update(
            base=base,
            conditional=c,
            flags=np.array([[True, False]]),
            labels=np.ones_like(base),
        )
        a = np.array([[1, 0]])
        _, stats = study.paths(raw, a, f)
        self.assertEqual(stats["signed"]["recoveredHistories"], 1)
        full = study.replay(raw, a, np.ones(1, int))
        self.assertEqual(full[0, 0], base[0, 0])
        self.assertEqual(full[0, 1], full[0, 2])
        shortened = {k: x[:, :3] for k, x in raw.items()}
        np.testing.assert_array_equal(
            full[:, :3], study.replay(shortened, a, np.ones(1, int))
        )
        np.testing.assert_array_equal(study.replay(raw, a, np.array([-1])), base)
        self.assertFalse(np.allclose(full, study.replay(raw, a, np.zeros(1, int))))
