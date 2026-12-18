"""R1836–37. Rebuild a query using only the displayed slots and one bit."""

import unittest

import numpy as np
import rtm_trust_analog_location_bound as bound
import rtm_trust_analog_write_checks as example
import torch


class Locations(unittest.TestCase):
    def test_visibility(self):
        d = example.Analog()
        d.setUp()
        learn = bound.learn
        bank = learn.exp.episodes(d.pair, d.y)
        current, opposite = learn.trial.make(d.pair, bank, d.idx, d.dist)
        m = d.pair[0][2, ..., 1::2].sum(-1).ravel()[d.idx]
        for j, x in enumerate(
            bound.trial.counterfactuals(d.pair, d.pair, d.y, d.idx, d.dist)
        ):
            for i in range(8):
                mask = learn.trial.MASKS[i]
                shown = np.logical_xor(d.y[d.idx], mask)
                r = learn.study.posterior(shown, m, 0.5)
                p = r.copy()
                if i == j + 1:
                    p[:] = 0
                    p[:, j + 1] = 1
                else:
                    p[:, j + 1] = 0
                    p /= p.sum(-1, keepdims=True)
                out = torch.zeros_like(current)
                for h, flip in enumerate(learn.trial.MASKS[:8]):
                    out += torch.from_numpy(p[:, h, None]) * learn.trial.combine(
                        current, opposite, mask ^ flip
                    )
                torch.testing.assert_close(out, x[i], atol=1e-14, rtol=0)

    def test_best_query(self):
        rng = np.random.default_rng(183701)
        changes = rng.normal(size=(2, 16)) * 0.1
        m = rng.random(16)
        y = rng.integers(2, size=16)
        p = rng.random((2, 16)) * 2
        opts = rng.random((7, 2, 16)) * 2
        best, single = bound.envelope(m, changes, 0.25, y, p, opts)
        for j in range(7):
            lo = np.minimum(1, np.minimum(p, opts[j]))
            hi = np.maximum(1, np.maximum(p, opts[j]))

            def loss(h):
                return (
                    0.75 * (m + h * changes[0] - y) ** 2
                    + 0.25 * (m + h * changes[1] - y) ** 2
                )

            gain = loss(1) - loss(np.linspace(lo, hi, 2001)).min(0)
            np.testing.assert_allclose(single[j], gain, rtol=0, atol=1e-7)
            self.assertTrue((gain <= best + 1e-14).all())
