import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_noisyaudit_check as old
import rtm_repair_orientuse_check as audit
from test_repair_noisyaudit_check import _execute, _fixture


class OrientationPolicies(unittest.TestCase):
    def setUp(self):
        self.data, self.fixed = _fixture()
        self.alpha = np.zeros(12)
        self.alpha[0] = np.log(4.0)
        self.fixed["signal"] = np.random.default_rng(82).uniform(-1.0, 1.0, (8, 128))
        self.fixed["signal"][:, 1] = 1e-12
        tools = patch.dict(
            "sys.modules",
            {"rtm_repair_farbank_tools": SimpleNamespace(execute=_execute)},
        )
        tools.start()
        self.addCleanup(tools.stop)

    def test_old_and_fresh_shapes(self):
        _, state, live, answers = old.rebuild(self.data, self.fixed)
        for fresh, n in ((False, 18), (True, 23)):
            q, s, l, d = audit.rebuild(self.data, self.fixed, self.alpha, fresh)
            expected = np.array([0.8, 0.2, 0.5])[np.arange(16) % 3]
            np.testing.assert_allclose(
                q, [expected, expected, 1 - expected, 1 - expected], atol=1e-14
            )
            self.assertEqual(s.shape, (4, 2, 2, 11, 16))
            self.assertEqual(l.shape, (4, 2, 2, 11, 128))
            self.assertEqual(d.shape, (2, 4, 2, 2, 11, n, 128))
            self.assertEqual(d.dtype, np.int8)
            np.testing.assert_array_equal(s[:, :, :, :8], state)
            np.testing.assert_array_equal(l[:, :, :, :8], live)
            np.testing.assert_array_equal(d[:, :, :, :, :8, :18], answers)

    def test_posterior_by_enumeration(self):
        hypotheses = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
        for q in (0.0, 0.1, 0.23, 0.5, 0.6, 0.75, 0.95, 1.0):
            for reply in (-1, 1):
                weight = np.array([0.7, 0.1, 0.1, 0.1]) * [q, q, 1 - q, 1 - q]
                weight *= np.where(hypotheses[:, 0] == reply, 0.8, 0.2)
                prob = np.average(hypotheses > 0, axis=0, weights=weight)
                np.testing.assert_allclose(
                    audit._posterior(q, reply), prob, atol=1e-14, rtol=0
                )

    def test_adaptive_uses_old_live_priority(self):
        # The new signal favors another request. Only the old first minimum
        # can select a live call, and it must override every reader.
        self.fixed["signal"][:] = 0.99
        self.fixed["signal"][:, 112:] = 0
        q, s, live, d = audit.rebuild(self.data, self.fixed, self.alpha, True)
        for w, k in np.ndindex(4, 16):
            i = 16 * w + k
            self.assertFalse(live[w, :, :, 10, 112 + k].any())
            if q[w, k] > 0.5 + 1e-12:
                self.assertTrue(live[w, :, :, 10, i].all())
                np.testing.assert_array_equal(s[w, :, :, 10, k], w)
                for side in (0, 1):
                    np.testing.assert_array_equal(
                        d[:, w, :, side, 10, :, i], 1 if side == k % 2 else -1
                    )
            elif q[w, k] < 0.5 - 1e-12:
                self.assertFalse(live[w, :, :, 10, i].any())
                # For this synthetic coefficient, q below 0.5 coincides with C below zero.
                np.testing.assert_array_equal(s[w, :, :, 10, k], s[w, :, :, 4, k])
            else:
                self.assertFalse(live[w, :, :, 10, i].any())
                np.testing.assert_array_equal(s[w, :, :, 10, k], s[w, :, :, 3, k])

    def test_near_ties_and_away_from_old_confidence(self):
        # Probabilities within 5e-13 of 1/2 force a past call and suspension.
        alpha = np.zeros(12)
        alpha[0] = 2e-12
        _, s, live, _ = audit.rebuild(self.data, self.fixed, alpha)
        self.assertFalse(live[:, :, :, 10].any())
        np.testing.assert_array_equal(s[:, :, :, 10], s[:, :, :, 3])
        # Reversing the coefficient changes the adaptive policy but not C.
        _, s, live, _ = audit.rebuild(self.data, self.fixed, -self.alpha)
        self.assertTrue(live[0, :, :, 10, 1].all())
        self.assertFalse(live[0, :, :, 10, 0].any())
        np.testing.assert_array_equal(s[0, :, 0, 10, 0], [3, 2])
        np.testing.assert_array_equal(s[0, :, 1, 10, 0], [2, 3])
        # On a true tie a negative reply leaves both hard labels intact,
        # while the selective policy suspends both.
        np.testing.assert_array_equal(s[0, :, 1, 8, 2], 0)
        np.testing.assert_array_equal(s[0, :, 1, 9, 2], 8)

    def test_selected_external_readers_by_state(self):
        _, s, live, d = audit.rebuild(self.data, self.fixed, self.alpha, True)
        blank = self.fixed["choice"][:, 0]
        margin = self.fixed["values"][:, 0]
        for state in range(9):
            rows = np.nonzero((s[..., np.arange(128) % 16] == state) & ~live)
            self.assertGreater(len(rows[0]), 0)
            expected = np.repeat(blank[:, None], 5, axis=1)
            if state < 8:
                signal = self.fixed["signal"][state]
                values = np.stack(
                    [
                        np.broadcast_to(signal, margin.shape),
                        *[margin + g * signal for g in (1, 4, 16, 64)],
                    ],
                    axis=1,
                )
                expected = np.where(abs(values) > 1e-12, np.sign(values), 0)
            after = d[..., 18:, :].transpose(1, 2, 3, 4, 6, 0, 5)[rows]
            np.testing.assert_array_equal(
                after, expected[:, :, rows[-1]].transpose(2, 0, 1)
            )

    def test_malformed_alpha(self):
        for bad in (np.zeros(11), np.full(12, np.nan)):
            with self.assertRaises(ValueError):
                audit.rebuild(self.data, self.fixed, bad)
