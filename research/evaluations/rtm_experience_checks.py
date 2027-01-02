"""Independent scalar checks for the vectorized experience stream."""

import unittest
from itertools import product

import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import rtm_retained_relation as retain
import torch

from rtm_model.revision_memory import MASKS, RevisionWeights


class TrustChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.w = RevisionWeights.load(trust.plan.WEIGHTS)
        cls.scopes = early.histories(679)
        cls.counts = sum(cls.w.posterior(history) for history, _ in cls.scopes[1:])

    def test_equivalent_scalar_sequential_update(self):
        w = self.w
        history, rows = self.scopes[0]
        p = w.posterior(history[:1])
        inputs = [r[:4] for r in rows]
        outputs, _, _ = trust.scope_predictions(w, p, inputs, self.counts)
        for index, (gate, route, target, states) in enumerate(inputs):
            expected = w.relations(p, gate, route, target, states)[0]
            torch.testing.assert_close(outputs["online"][index], expected, rtol=0, atol=1e-12)
            for lane, (known, seen) in enumerate(states):
                p = p * w.models[:, lane, :, gate][..., (MASKS & known) == seen].sum(-1)
            p = p / p.sum(-1, keepdim=True)

    def test_no_lookahead_or_target(self):
        history, rows = self.scopes[3]
        prior = self.w.posterior(history[:1])
        inputs = [r[:4] for r in rows]
        long, _, _ = trust.scope_predictions(self.w, prior, inputs, self.counts)
        short, _, _ = trust.scope_predictions(self.w, prior, inputs[:11], self.counts)
        for name, modes in long.items():
            torch.testing.assert_close(modes[:11], short[name], atol=1e-12, rtol=0)
        gate, route, target, _ = inputs[0]
        for lane in range(2):
            states = [(0, 0), (0, 0)]
            states[lane] = (1 << target, 0)
            with self.assertRaises(AssertionError):
                trust.observations(self.w, [(gate, route, target, states)])

    def test_retention_against_explicit_paths(self):
        first = torch.tensor([0.7, 0.3], dtype=torch.float64)
        prior = first.flip(0)
        logs = torch.tensor([[0.6, 0.4], [0.2, 0.8], [0.1, 0.9], [0.9, 0.1], [0.4, 0.6]], dtype=torch.float64).log()
        states, switches = retain.retained(first, prior, logs, ((3, 4),))
        paths = [((0,), a, b, float(first[a] * prior[b])) for a, b in product(range(2), repeat=2)]
        for step, likelihood in enumerate(logs.exp()):
            phase_probs = torch.zeros_like(states[0, step])
            normalizer = sum(entry[-1] for entry in paths)
            weighted = []
            for seq, a, b, mass in paths:
                idx = b if seq[-1] == 1 else a
                phase_probs[idx] += mass / normalizer
                weighted.append((seq, a, b, mass * float(likelihood[idx])))
            torch.testing.assert_close(states[0, step], phase_probs, atol=1e-12, rtol=0)
            ratio = sum(m for seq, _, _, m in weighted if seq[-1] == 1) / sum(m for *_, m in weighted)
            self.assertAlmostEqual(float(switches[0, step]), ratio, places=12)
            paths = []
            for seq, a, b, mass in weighted:
                advance = (1 / 3, 1 / 4, 0)[seq[-1]]
                paths.append(((*seq, seq[-1]), a, b, mass * (1 - advance)))
                if advance:
                    paths.append(((*seq, seq[-1] + 1), a, b, mass * advance))

    def test_retraction_recomputes_trust(self):
        history, rows = self.scopes[5]
        first = self.w.posterior(history[:1])
        inputs = [r[:4] for r in rows]
        original, old_ratios, _ = trust.scope_predictions(self.w, first, inputs, self.counts)
        removed = inputs[12:28]
        del inputs[12:28]
        shortened, _, _ = trust.scope_predictions(self.w, first, inputs, self.counts)
        for key, values in original.items():
            torch.testing.assert_close(values[:12], shortened[key][:12], atol=1e-12, rtol=0)
        inputs[12:12] = removed
        restored, ratios, _ = trust.scope_predictions(self.w, first, inputs, self.counts)
        self.assertTrue(torch.equal(ratios, old_ratios))
        for key, values in original.items():
            self.assertTrue(torch.equal(values, restored[key]))


if __name__ == "__main__":
    unittest.main()
