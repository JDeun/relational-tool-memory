"""Causality, limiting cases and retraction for the duration posterior."""

import unittest

import rtm_duration_recall as dr
import rtm_early_revision_transfer as early
import rtm_family_evidence as family
import rtm_partial_transfer as transfer
import torch


class DurationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.w = dr.RevisionWeights.load(dr.plan.WEIGHTS)
        cls.history, rows = early.histories(679)[3]
        cls.inputs = [row[:4] for row in rows]
        cls.first = cls.w.posterior(cls.history[:1])[0]
        cls.joint, cls.logs = dr.trust.observations(cls.w, cls.inputs)

    def test_family_decisions_only_use_prefix(self):
        def predict(stop):
            return family.predict(self.w.prior, self.first, self.joint[:stop], self.logs[:stop])

        before, original = predict(64)
        for stop in (1, 11, 50):
            after, choice = predict(stop)
            for key in before:
                torch.testing.assert_close(before[key][:stop], after[key], rtol=0, atol=1e-12)
            self.assertTrue(torch.equal(original[:stop], choice))

    def test_coupled_transition(self):
        prior = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        parent = torch.tensor([0, 0, 2])
        first = prior.flip(0)
        matrix = transfer.transitions(prior, parent)["partial"]
        expected = 0.1 * prior + 0.9 * torch.tensor([[0, 1, 0], [1, 0, 0], [0.2, 0.3, 0.5]], dtype=torch.float64)
        torch.testing.assert_close(matrix, expected, atol=1e-12, rtol=0)
        evidence = prior.new_tensor([[0.3, 0.8, 0.1], [0.7, 0.2, 0.8], [0.5, 0.8, 0.1]])
        priors, probs = dr.duration(first, matrix, evidence.log(), 1, 1, 1, 1)
        self.assertEqual(probs.tolist(), [0, 1, 0])
        joint = (first * evidence[0])[:, None] * matrix
        torch.testing.assert_close(priors[1], joint.sum(0) / joint.sum(), atol=1e-12, rtol=0)
        joint = joint * evidence[1]
        torch.testing.assert_close(priors[2], joint.sum(1) / joint.sum(), atol=1e-12, rtol=0)

    def test_geometric_limit(self):
        states, probs = dr.duration(self.first, self.w.prior, self.logs, 1, 1 / 32, 1 / 8)
        modes = dr.trust.forecasts(self.joint, states[None])[0]
        ref, odds = dr.adaptive.predict(self.w, self.history, self.inputs)
        _, active = dr.retain.retained(self.first, self.w.prior, self.logs, ((32, 8),))
        torch.testing.assert_close(probs, active[0] * odds.sigmoid(), rtol=0, atol=1e-12)
        torch.testing.assert_close(modes[:, 1::2].sum(-1), ref["mix1"], rtol=0, atol=1e-12)

    def test_no_change(self):
        priors, probs = dr.duration(self.first, self.w.prior, self.logs, chance=0)
        torch.testing.assert_close(priors, dr.trust.update(self.first, self.logs), rtol=0, atol=1e-12)
        self.assertFalse(probs.any())

    def test_known_duration(self):
        priors, probs = dr.duration(self.first, self.w.prior, self.logs, 4, 1, 1, 1)
        self.assertEqual(probs.tolist(), [0] * 4 + [1] * 4 + [0] * 56)
        expected = dr.trust.update(self.first, torch.cat([self.logs[:4], self.logs[8:]]))
        torch.testing.assert_close(priors[8:], expected[4:], rtol=0, atol=1e-12)

    def test_retract_restore(self):
        rows = self.inputs.copy()

        def run():
            return dr.predict(self.w, self.history, rows, 0.25)

        original = run()
        removed = rows[20:32]
        del rows[20:32]
        partial = run()
        rows[20:20] = removed
        for x, y, z in zip(original, partial, run(), strict=True):
            torch.testing.assert_close(x[:20], y[:20], rtol=0, atol=1e-12)
            self.assertFalse(torch.equal(x[32:], y[20:]))
            self.assertTrue(torch.equal(x, z))


if __name__ == "__main__":
    unittest.main()
