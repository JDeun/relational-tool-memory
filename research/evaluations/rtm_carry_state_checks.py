"""Check the factored memory against the original dense retained/temporary law."""

import unittest

import numpy as np
import rtm_carry_state as state
import rtm_noisy_confirmation as noise
import torch


def dense(first, prior, rows, ledger, scores):
    model = noise.NoisyFilter(
        torch.from_numpy(first), torch.from_numpy(prior), error=0.01
    )
    history = state.factors.history
    before, post = [], []
    for t, row in enumerate(rows):
        before.append(history.before(model, row[1]).numpy())
        factors = np.exp(scores[t])
        model.fixed *= factors[0]
        model.waiting *= factors[0]
        model.active[0] *= factors[1]
        model.active[1] *= factors[2]
        post.append(history.credit.factor(model, *row, ledger.get(t)).numpy())
    return np.stack(before), np.stack(post)


def inputs(k, n):
    rng = np.random.default_rng(110001 + k)
    first, prior = rng.dirichlet(np.ones(k), size=2)
    rows = []
    for t in range(n):
        base = rng.dirichlet(np.ones(16), size=k)
        point = 1 + t % 3
        obs = base * (((np.arange(16) >> point) & 1) == t % 2)
        rows.append((torch.from_numpy(obs), torch.from_numpy(base), point, t % 2))
    ledger = {int(i): int(rng.integers(2)) for i in rng.choice(n, 8, replace=False)}
    model = noise.NoisyFilter(
        torch.from_numpy(first), torch.from_numpy(prior), error=0.01
    )
    data = state.factors.factors(
        ([model], torch.ones(1, dtype=torch.float64)), rows, ledger
    )
    scores = rng.normal(size=(2, n, 3))
    scores[:, 0] = 0
    return first, prior, rows, ledger, data, scores


class CarriedCauseChecks(unittest.TestCase):
    def test_dense(self):
        for k, n in ((5, 64), (99, 12)):
            first, prior, rows, ledger, data, scores = inputs(k, n)
            before, local, post = state.kernel(data, scores)
            for j, signal in enumerate(scores):
                ref, target = dense(first, prior, rows, ledger, signal)
                np.testing.assert_allclose(before[j], ref, rtol=0, atol=1e-12)
                np.testing.assert_allclose(post[j], target, rtol=0, atol=1e-12)
            np.testing.assert_allclose(local.sum((-1, -2)), 1, rtol=0, atol=1e-12)
            self.assertGreater(abs(post - local).max(), 0.01)

    def test_removal_and_order(self):
        *_, data, scores = inputs(7, 20)
        ref = state.kernel(data, scores)[2]
        withdrawn = scores.copy()
        withdrawn[:, 7] = 0
        trial = state.kernel(data, withdrawn)[2]
        np.testing.assert_array_equal(ref[:, :7], trial[:, :7])
        self.assertGreater(abs(ref[:, 8:] - trial[:, 8:]).max(), 1e-6)
        withdrawn[:, 7] = scores[:, 7]
        np.testing.assert_array_equal(state.kernel(data, withdrawn)[2], ref)
        np.testing.assert_allclose(
            state.kernel(data, scores + 5)[2], ref, rtol=0, atol=1e-12
        )
