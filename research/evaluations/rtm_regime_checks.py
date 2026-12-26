"""Independent checks of temporal information boundaries and delayed decisions."""

from unittest import TestCase, main

import numpy as np
import rtm_regime_trial as regime
import torch
from rtm_delayed_confirmation import conditional, normalize
from rtm_population_mixture import checks, mixture
from rtm_residual_trial import decompose


class RegimeChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_three_state_prefixes(self):
        checks()
        rng = np.random.default_rng(754)
        last = rng.random((8, 32))
        for t in range(32):
            changed = last.copy()
            changed[:, t:] = rng.random((8, 32 - t))
            np.testing.assert_array_equal(mixture(last)[:, : t + 1], mixture(changed)[:, : t + 1])

    def test_response_reordering(self):
        rng = np.random.default_rng(751)
        for row in rng.dirichlet(np.full(16, 0.4), 32):
            for point in range(1, 4):
                predict = conditional(normalize(torch.tensor(row), point))
                for reply in range(2):
                    evidence = np.array([0.99 if i >> point & 1 == reply else 0.01 for i in range(16)])
                    expected = (row * evidence)[1::2].sum() / (row * evidence).sum()
                    self.assertAlmostEqual(float(predict[reply]), expected, places=12)

    def test_blind_record_and_replay(self):
        gen = torch.Generator().manual_seed(756)
        first = torch.tensor([0.8, 0.2], dtype=torch.float64)
        prior = first.flip(0)
        rows = []
        for j in range(12):
            base = torch.randn(2, 16, generator=gen, dtype=torch.float64).softmax(1)
            point = 1 + j % 3
            witness = j % 2
            obs = base * (((torch.arange(16) >> point) & 1) == witness)
            rows.append((obs, base, point, witness))
        ledger = {i: i % 2 for i in (3, 5, 8, 9)}
        pred, before = regime.trace(first, prior, rows, ledger)
        changed, altered = regime.trace(first, prior, rows, ledger | {5: 0})
        np.testing.assert_array_equal(pred[:5], changed[:5])
        for a, b in zip(before[5], altered[5], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertGreater(np.abs(pred[5] - changed[5]).max(), 0.001)
        for rate in (0.05, 0.5, 0.95):
            direct = regime.ret.rel.learn.restore.replay_fixed(
                (torch.lerp(prior, first, rate), prior, rows), ledger, regime.ret.rel.learn.FIXED
            )
            expected = regime.ret.rel.learn.restore.forecast(direct)
            np.testing.assert_allclose(regime.pop.estimate(pred, rate), expected.numpy(), atol=1e-12, rtol=0)
            for i, (p, a, c) in before.items():
                w = rate * p / (rate * p + (1 - rate) * (1 - p))
                q = conditional(torch.lerp(c, a, w))[ledger[i]]
                torch.testing.assert_close(q, expected[i], atol=1e-12, rtol=0)

    def test_residual_oracle(self):
        p = np.array([0.4, 0.6])
        labels = np.array([1, 0])
        self.assertEqual(decompose(p, p, labels)["maxGain"], 0.0)
        self.assertEqual(decompose(p, 1 - labels, labels)["bestWeight"], 0.0)
        self.assertAlmostEqual(decompose(p, labels, labels)["maxGain"], 0.36)
        y = np.array([1, 1])
        self.assertAlmostEqual(decompose(p, labels, y)["bestWeight"], 1 / 6)


if __name__ == "__main__":
    main()
