"""Check timing value, branch secrecy, and one-correction accounting."""

import unittest

import numpy as np
import rtm_trust_cause_early_score as study

early = study.early


class Timing(unittest.TestCase):
    def test_information(self):
        for q in (0.2, 0.5, 0.8):
            for r in (0.01, 0.13, 0.25):
                value, e, _, _ = early.signals(q, 0.9, 0.3, r)
                pred = (1 - e) * 0.9 + e * 0.3

                def loss(p, e=e):
                    return (1 - e) * (0.9 * (1 - p) ** 2 + 0.1 * p * p) + e * (
                        0.3 * (1 - p) ** 2 + 0.7 * p * p
                    )

                self.assertAlmostEqual(loss(pred) - ((1 - e) * 0.09 + e * 0.21), value)

    def test_prefix(self):
        raw = early.read(True)
        check, _, q, p, _ = raw
        v = early.opportunities(raw)
        limits = early.thresholds(v)
        selected = early.select(v, limits)
        # Re-label the source answer and flip the delivered branch too.
        for t in (0, 4, 7):
            pos = np.nonzero(check)[1].reshape(-1, 8)[:, t]
            ids = np.arange(len(pos))
            x, y = q.copy(), p.copy()
            x[:, ids, pos] = q[::-1, ids, pos]
            y[:2, ids, pos] = p[1::-1, ids, pos]
            alt = early.opportunities((check, None, x, y, None))
            b = early.select(alt, limits)
            other = np.arange(256) ^ (1 << (7 - t))
            np.testing.assert_array_equal(selected <= t, b[:, other] <= t)
            np.testing.assert_array_equal(alt[t][::-1], v[t])

    def test_wait(self):
        v = early.opportunities(early.read(True))
        lim = early.thresholds(v)
        # At opportunity seven, value of waiting integrates over both possible truths.
        t = 6
        for bit in (0, 1):
            h = 5
            branch = 2 * h + bit
            score = v[t][:, :, branch]
            wait = lim[t][:, branch]
            e = score[..., 1:2]
            value = np.maximum(score, (1 - e) * wait[0] + e * wait[1]).mean(1)
            r = early.RATES[t][branch]
            np.testing.assert_allclose(
                lim[t - 1][bit, h], (1 - r) * value[0] + r * value[1]
            )

    def test_accounting(self):
        raw = tuple(
            v[:3] if k < 2 else v[:, :3] for k, v in enumerate(early.read(True))
        )
        y = np.zeros((3, 64))
        choice = np.full((3, 256), 2, int)
        out = study.policies(raw, y, {"test": choice})
        np.testing.assert_allclose(out["test"], out["at3"])
        np.testing.assert_array_equal(
            out["test"][raw[1] != 2], out["delayed"][raw[1] != 2]
        )
        np.testing.assert_allclose(
            out["test"][raw[1] == 2], (raw[3][0] ** 2)[raw[1] == 2]
        )
