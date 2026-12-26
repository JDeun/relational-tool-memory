import unittest

import numpy as np
import torch

from research.runtime.rtm_paired_trust import PairedTrust, summary


class TestPairedTrust(unittest.TestCase):
    def test_explicit_normalization_and_scales(self):
        rng = np.random.default_rng(84)
        x = np.column_stack([np.ones(40), rng.normal(size=(40, 3)), np.zeros(40)])
        p = rng.random(40)
        d = rng.random(40) - p
        w = rng.random(40)
        y = rng.integers(2, size=40)
        model = PairedTrust(*summary(x, p, d, y, w))
        total = (w * d**2).sum()
        rms = np.sqrt((x[:, :4] ** 2 * (w * d**2)[:, None]).sum(0) / total)
        factor = np.sqrt(w / total)
        a = x[:, :4] / rms * (factor * d)[:, None]
        b = (y - p - d) * factor
        expected = np.linalg.lstsq(
            np.vstack([a, np.sqrt(0.1) * np.eye(4)]), np.r_[b, np.zeros(4)], rcond=None
        )[0]
        np.testing.assert_allclose(
            model.coefficient.numpy(), np.r_[expected / rms, 0], atol=1e-12
        )
        output = model(*map(torch.from_numpy, (x, p, d))).numpy()
        np.testing.assert_allclose(
            output, p + d * np.clip(1 + x[:, :4] / rms @ expected, 0, 1), atol=1e-12
        )

    def test_no_evidence_and_reversal(self):
        x = np.ones((2, 1))
        p = np.array([0.1, 0.9])
        d = np.array([0.5, -0.5])
        unchanged = PairedTrust(*summary(x, p, d, p, np.zeros(2)))
        inputs = list(map(torch.from_numpy, (x, p, d)))
        np.testing.assert_allclose(unchanged(*inputs), p + d)
        opposite = PairedTrust(*summary(x, p, d, np.array([0.0, 1.0]), np.ones(2)))
        np.testing.assert_allclose(opposite(*inputs), p)

    def test_reject_bad_weight(self):
        v = np.ones(2)
        with self.assertRaises(ValueError):
            summary(v[:, None], v, v, v, -v)

    def test_unseen_refresh_and_symmetry(self):
        import rtm_carry_online_budget_paired_trust as trial

        shape = (1, 1, 1, 64)
        doc = {
            "steps": np.array([[0, 1, 2, 3, 4, 5, 20, 50]]),
            "one": np.full(shape, 0.3),
            "ab": np.full(shape, 0.4),
            "two": np.full(shape, 0.6),
            "indices": np.array([0, 1]).reshape(2, 1, 1, 1),
            "flips": np.zeros((1, 1), int),
        }
        prob = np.full(shape[1:], 0.3)
        values = np.zeros((2, 2, *shape))
        rows = np.zeros((2, 2, 8))
        args = doc, 0, prob, values, rows
        ix, first, now, x, d, _ = trial.observations(*args)
        rows[1] = 1
        prob[..., 20:] = 0.1
        _, _, _, z, other, _ = trial.observations(*args)
        self.assertEqual(ix[-1].min(), 7)
        early = ix[-1] < 20
        np.testing.assert_array_equal(x[early], z[early])
        np.testing.assert_array_equal(d[early], other[early])
        self.assertFalse(np.array_equal(x[~early], z[~early]))
        r = np.arange(12).reshape(3, 2, 2) * 0.1
        a = trial.relation(r, first, now)
        r[:, 1] = 12
        b = trial.relation(r, first, now)
        np.testing.assert_array_equal(a[early], b[early])
        self.assertFalse(np.array_equal(a[~early], b[~early]))
        np.testing.assert_allclose(a.reshape(len(a), 2, 3, 2).sum(2), 0, atol=1e-14)
        np.testing.assert_allclose(trial.relation(np.zeros_like(r), first, now), 0)
