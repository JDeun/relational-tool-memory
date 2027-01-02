"""Reference checks for retrieval reliability, blind schedules and relation probes."""

from collections import defaultdict
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import rtm_relation_subspace as probe
import rtm_retrieval_prior as grid
import rtm_retrieval_trial as retrieval
import torch

b = retrieval.b


class RetrievalChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
        archive = b.fresh.read(Path("research/results/rtm-autoresearch-741-budget-evidence.json.gz"))
        cls.inputs, _, _ = next(grid.mis.inputs(cls.weights, archive))
        cls.scope = archive["sealed"]["data"]["groups"]["741"][0]

    def test_mixture_equals_marginal_likelihood(self):
        a, other, prior, rows, ledger = self.inputs
        for first in (a, other):
            forecasts, mem = retrieval.forecast(first, prior, rows, ledger)
            oracle = grid.grid(first, prior, rows, ledger)
            for key, rate in (("given", 1.0), ("ignore", 0.0), ("half", 0.5), ("high", 0.9)):
                torch.testing.assert_close(forecasts[key], oracle[:, grid.RATES.index(rate)], rtol=0, atol=1e-11)
            torch.testing.assert_close(first.new_tensor(mem)[:, 1::2].sum(1), forecasts["half"], atol=1e-12, rtol=0)

    def test_blind_does_not_consult_history_posterior(self):
        b.trial.select_fixture(741)
        # Use a logging stand-in because the archived decisions were not blind.
        causes = retrieval.rel.checks.causes
        with (
            patch.object(self.weights, "posterior", side_effect=AssertionError),
            patch.object(b.Inspections, "__getitem__", self.reveal),
        ):
            source, inputs, _ = causes.primary(self.weights, self.scope, blind=True)
            self.assertEqual(len(source.visible), 32)
            self.assertEqual(len(retrieval.rel.schedule(inputs)), 8)
            self.assertTrue(torch.equal(inputs[0], self.weights.prior))

    @staticmethod
    def reveal(source, i):
        source.visible[i] = i % 2
        return source.visible[i]

    def test_repair(self):
        first, wrong, prior, rows, ledger = self.inputs

        def evaluate(start):
            return retrieval.forecast(start, prior, rows, ledger)[1]

        original = evaluate(first)
        self.assertNotEqual(original, evaluate(wrong))
        self.assertEqual(original, evaluate(first))
        index = sorted(ledger)[2]
        ledger = ledger.copy()
        ledger[index] ^= 1
        self.assertEqual(original[:index], evaluate(first)[:index])
        ledger[index] ^= 1
        self.assertEqual(original, evaluate(first))

    def test_pairs_and_geometry(self):
        rows = probe.dataset()
        pairs = defaultdict(list)
        for i, (ctx, mass, q, d) in enumerate(rows):
            pairs[q].append((i // 512, ctx, d, mass))
        self.assertEqual(len(pairs), 512)
        for (a, ctx, d, x), (b_, other, e, y) in pairs.values():
            self.assertEqual((a, ctx, d), (b_, other, -e))
            for bit in range(4):
                self.assertAlmostEqual(
                    sum(u - v for i, (u, v) in enumerate(zip(x, y, strict=True)) if i & (1 << bit)), 0
                )
        w = torch.randn(128, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(744))
        balanced = probe.reshape(w)
        centered = balanced - balanced.mean(1, keepdim=True)
        s = torch.linalg.svdvals(centered)
        torch.testing.assert_close(s[1:15], s[1].expand(14))
        self.assertAlmostEqual(float(s[-1]), 0)
        self.assertAlmostEqual(float(s[0] ** 2 / s.square().sum()), 0.75)
        torch.testing.assert_close(probe.reshape(balanced), balanced)


if __name__ == "__main__":
    main()
