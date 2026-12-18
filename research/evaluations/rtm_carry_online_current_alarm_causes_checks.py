"""R2333–2338. State identities and joint-score contractions."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_causes_score as run
import rtm_carry_online_current_utility as utility
import rtm_carry_online_timeline as timeline
import torch


class Causes(unittest.TestCase):
    def test_source_order(self):
        # Synthetic waiting, temporary rule, sensor fault and recovered cohorts.
        raw = np.zeros((4, 2, 2, 8))
        for i in range(4):
            t = timeline.Timeline(1, [0], [0])
            t.check = True
            t.pos = np.zeros(9)
            wait = np.zeros((5, 1))
            old = np.zeros((5, 2, 16, 1))
            if i == 0:
                wait[0, 0] = 1
            elif i == 3:
                t.pool[0, 0, 0] = 1
            else:
                old[0, i - 1, 0, 0] = 1
            t.record(0, wait, old, 1.0, 0.0)
            raw[i, 0] = t.x[0]
        x = utility.features(raw)
        p = run.fit.masses(torch.from_numpy(x))
        np.testing.assert_array_equal(p, np.eye(4))
        v = torch.tensor([[-3.0, -1.0, 1.0, 3.0]], dtype=p.dtype).expand(4, 4)
        torch.testing.assert_close(run.fit.combine(p, v), v[0])
        np.testing.assert_array_equal(run.weighted(x, v.numpy()), v[0])
        self.assertFalse(run.fit.combine(torch.full_like(p, 0.25), v).any())

    def test_zero_signal_when_uniform(self):
        rng = np.random.default_rng(233305)
        x = np.full((11, 2, 8), 0.25)
        v = rng.normal(size=(11, 4))
        np.testing.assert_allclose(
            run.weighted(x, v - v.mean(-1, keepdims=True)), 0, atol=1e-15
        )
        x[0, 1, 3] = 0.3
        with self.assertRaises(AssertionError):
            run.weighted(x, v)

    def test_contraction(self):
        rng = torch.Generator().manual_seed(233301)
        rows, w, h = [
            torch.randn(*s, dtype=torch.double, generator=rng)
            for s in ((19, 2, 8), (2, 8, 8), (4, 8, 8))
        ]
        z = run.model.write(rows, w)
        scores = run.model.net.quadratic(z, h)
        direct = torch.einsum(
            "ni,kij,nj->nk", rows[:, 0], w[0] @ h @ w[1].T, rows[:, 1]
        )
        torch.testing.assert_close(direct, scores, atol=1e-11, rtol=0)
