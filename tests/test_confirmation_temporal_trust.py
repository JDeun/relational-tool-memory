import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_trust as s
import torch

t = s.trust


class TemporalTrust(unittest.TestCase):
    def test_no_lookahead(self):
        first = np.full(6, 12)
        later = np.array([9, 12, 14, 14, 14, 14])
        query = np.array([35, 55, 12, 14, 15, 16])
        np.testing.assert_array_equal(
            t.eligible(first, later, query), [0, 0, 0, 0, 1, 1]
        )
        with self.assertRaises(ValueError):
            t.eligible(first, later, first - 1)

    def test_restore_and_fallback(self):
        a = np.full((3, 6), 0.1)
        p = np.full(6, 0.4)
        keep = np.arange(6) > 3
        x = torch.zeros(3, 2, t.WIDTH, dtype=torch.float64)
        x[..., 7] = 1
        xs = [x.clone() for _ in t.VIEWS]
        xs[-1][..., 7] = 0
        b = torch.zeros(len(t.VIEWS), t.WIDTH, dtype=torch.float64)
        b[:, 7] = 0.5
        pred, _ = s.predict(xs, b, a, p, keep)
        np.testing.assert_allclose(pred[0, :, 4:], 0.25)
        np.testing.assert_array_equal(
            pred[:-1, :, :4], np.full((len(s.NAMES) - 1, 3, 4), 0.1)
        )
        np.testing.assert_allclose(pred[-3, :, 4:], 0.4)
        for j in (s.NAMES.index("disabled"), s.NAMES.index("reversed")):
            np.testing.assert_allclose(pred[j], a)

    def test_no_marker_or_label(self):
        q = torch.zeros(3, 1, 2, 2, 16, dtype=torch.float64)
        q[:, :, 0, :, 4] = 0.2
        q[:, :, :, 0, 11] = 0.3
        x = t.controls(q)
        self.assertEqual([v.shape[-1] for v in x], [48, 16, 16, 48])
        self.assertTrue(x[0].abs().max() > 0)
        torch.testing.assert_close(t.controls(q.flip(-2))[0], -x[0])
        q[..., 14] = 1
        with self.assertRaises(ValueError):
            t.controls(q)

    def test_ineligible_context(self):
        x = torch.ones(3, 2)
        with self.assertRaises(ValueError):
            t.context(x, x, x, x)
