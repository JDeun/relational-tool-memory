"""Test model-specific contrasts and shared draws independently of transformer execution."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_response_transfer_score as run


class Ports(unittest.TestCase):
    def test_contrasts(self):
        rng = np.random.default_rng(287301)
        vals = rng.normal(size=(2, 12, 6, 12))
        diffs = run.contrasts(vals[:, 1:] - vals[:, :1])
        for i in range(4):
            for j in range(5):
                target = 4 + j if j < 4 else 8 + i
                np.testing.assert_allclose(
                    diffs[:, i, j], vals[:, target] - vals[:, i], atol=1e-14, rtol=0
                )

    def test_joint(self):
        rng = np.random.default_rng(287302)
        loss = rng.random((5, 2, 12, 256))
        d = rng.integers(1, 65, (5, 6, 256))
        d[:, 0] = 64
        num = np.stack(
            [
                run.contrasts((v[:, 1:, None] - v[:, :1, None]) * w[None, None])
                for v, w in zip(loss, d, strict=True)
            ]
        )
        ref = {"profiles": {}}
        expected = []
        for i, env in enumerate(("usual", "shifted")):
            s = slice(128 * i, 128 * (i + 1))
            rng = np.random.default_rng(run.prev.SEEDS[i])
            weights = np.stack(
                [
                    rng.multinomial(32, np.ones(32) / 32, (80, 4)).reshape(80, 128)
                    for _ in range(5)
                ]
            )
            for t, name in enumerate(("alarm", "fourth")):
                ref["profiles"][f"{env}/{name}"] = {
                    "brier": {"gated": loss[:, t, 0, s].mean()},
                    "gains": {
                        k: {
                            p: num[:, t, 0, j, r, s].sum() / d[:, r, s].sum()
                            for r, p in enumerate(run.prev.PHASES)
                        }
                        for j, k in enumerate(run.CONTROLS[:-1])
                    },
                }
                for j, c, r in np.ndindex(4, 5, 2):
                    den = d[:, r, s]
                    a = loss[:, t, 4 + c if c < 4 else 8 + j, s] - loss[:, t, j, s]
                    est = np.average(a, weights=den)
                    samples = np.einsum("bih,bh->i", weights, a * den) / np.einsum(
                        "bih,bh->i", weights, den
                    )
                    expected.append(abs(samples - est) / samples.std(ddof=1))
        with patch.object(run.prev.cohorts, "DRAWS", 80):
            result = run.analyze(num, d, loss, ref)
        self.assertEqual(len(result["rows"]), 160)
        self.assertAlmostEqual(
            result["critical"], np.quantile(np.max(expected, axis=0), 0.95)
        )

    def test_pair_bilinear(self):
        rng = np.random.default_rng(287303)
        x = rng.normal(size=(80, 2, 8))
        w = rng.normal(size=(2, 8, 8))
        h = rng.normal(size=(4, 8, 8))
        expected = np.stack(
            [np.sum(((x[:, 0] @ w[0]) @ v) * (x[:, 1] @ w[1]), axis=-1) for v in h], -1
        )
        np.testing.assert_allclose(
            run.linear(x, w, h, 0.5), expected * 2, atol=1e-12, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
