import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_onset_trust as m
import torch


class Trust(unittest.TestCase):
    def test_gate(self):
        x = torch.tensor(
            [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 3.0], [0.2, 0.3]],
            dtype=torch.float64,
        )
        a, p, v = [x.new_tensor([z]).expand(5) for z in (0.4, 0.2, 0.8)]
        out, w = m.OnsetTrust(torch.eye(2, dtype=x.dtype))(x, a, p, v)
        torch.testing.assert_close(out, x.new_tensor([0.4, 0.2, 0.8, 0.65, 0.48]))
        torch.testing.assert_close(w.sum(-1), torch.ones_like(a))
        self.assertTrue((w >= 0).all())
        b = x.new_tensor([[3.0, 1.0], [-1.0, 2.0]])
        z = m.training_design(x, a, p, v)
        torch.testing.assert_close(
            z @ b.flatten(), (x @ b.T * torch.stack([p - a, v - a], -1)).sum(-1)
        )
        with self.assertRaises(ValueError):
            m.OnsetTrust(b)(x * torch.nan, a, p, v)

    def test_outer_fold_isolation(self):
        # Four panels with fake responses. Flipping one changes only other fits.
        rng = np.random.default_rng(5552)
        x = torch.from_numpy(rng.normal(size=(4, 3, 8, m.D)))
        x = x.reshape(4, 3, 8, 2, -1)
        x[..., m.WIDTH - 48 :] = 0
        x = x.flatten(-2)

        def fit(y):
            stats = np.zeros((4, len(m.VIEWS), m.D, m.D + 1))
            for i in range(4):
                for f in m.folds(i, True):
                    m.r.base.add(
                        stats[f, 0], x[i], np.zeros((3, 8)), np.ones((2, 3, 8)), y[i]
                    )
            return m.solve(stats)

        y = rng.integers(0, 2, (4, 8))
        before = fit(y)
        y[2] = 1 - y[2]
        after = fit(y)
        np.testing.assert_array_equal(before[2], after[2])
        self.assertGreater(abs(before[0] - after[0]).max(), 0.0)
        self.assertEqual(m.folds(2, False), [2])

    def test_arms_and_locked_removal(self):
        raw = torch.ones(3, 2, 54, dtype=torch.float64)
        extra = [raw.clone() for _ in range(5)]
        extra[-1][..., 6:] = 0
        ctx = raw[..., :5]
        views = list(m.variants(raw, extra, ctx))
        self.assertEqual(len(views), 7)
        self.assertFalse(views[5][..., 59:].any())
        beta = raw.new_zeros((7, 2, m.WIDTH))
        beta[0, 1, -1] = 1
        a = raw[..., 0] * 0.2
        y, r = m.predictions(views, beta, a, a[0], a[0] + 0.4)
        np.testing.assert_allclose(y[0], 0.6)
        np.testing.assert_allclose(y[7:9], 0.2)
        np.testing.assert_allclose(r[..., 2], 1.0)

    def test_audit_rejects_drift(self):
        case = {
            "blocks": [0.0, 0.0, 0.0],
            "guards": [0.0, 0.0, 0.0],
            "means": [1.0],
            "pass": True,
            "errors": {},
        }
        test = case | {"means": [0.5]}
        m.audit(test, case, case, case)
        self.assertFalse(test["pass"])
        test["blocks"] = [1.0, 0.0, 0.0]
        with self.assertRaises(AssertionError):
            m.audit(test, case, case, case)
