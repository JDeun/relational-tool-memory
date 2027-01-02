"""Verify buying decisions, causal masking, and agreement with direct mask sums."""

import unittest

import rtm_probe_budget as policy
import torch


class ProbeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        weights = policy.dr.RevisionWeights.load(policy.dr.plan.WEIGHTS)
        _, cls.public, cls.outcomes, _, cls.reference = next(policy.streams(718, weights))
        cls.thresholds = {"gain": 0.008734794452524444, "uncertainty": 0.22322850045596232}

    def test_masked_and_non_anticipating(self):
        for rule in ("gain", "uncertainty", "hash"):
            options = {"random_first": [i % 3 == 0 for i in range(32)]}
            result, selected, _ = policy.play(self.public, self.outcomes, rule, self.thresholds, **options)
            self.assertTrue(all(a != b for a, b in zip(selected[::2], selected[1::2], strict=True)))
            available = {i: self.outcomes[i] for i, use in enumerate(selected) if use}
            replay, again, _ = policy.play(self.public, available, rule, self.thresholds, **options)
            self.assertEqual(again, selected)
            self.assertTrue(torch.equal(replay, result))
            first = min(available)
            del available[first]
            with self.assertRaises(KeyError):
                policy.play(self.public, available, rule, self.thresholds, **options)
            prior, start, joint, points = self.public
            modified = joint.clone()
            modified[32:] = modified[32:].flip(0)
            changed = (prior, start, modified, points[:32] + points[32:][::-1])
            new, choices, _ = policy.play(
                changed, self.outcomes[:32] + self.outcomes[32:][::-1], rule, self.thresholds, **options
            )
            self.assertEqual(selected[:32], choices[:32])
            self.assertTrue(torch.equal(new[:32], result[:32]))

    def test_reference_and_normalization(self):
        memory = []
        result, _, _ = policy.play(self.public, self.outcomes, "all", {}, memories=memory)
        torch.testing.assert_close(result, torch.tensor(self.reference, dtype=torch.float64), rtol=0, atol=1e-12)
        values = torch.tensor(memory, dtype=torch.float64)
        torch.testing.assert_close(values.sum(-1), torch.ones_like(result), rtol=0, atol=1e-12)
        torch.testing.assert_close(values[:, 1::2].sum(-1), result, rtol=0, atol=1e-12)

    def test_empty_probe_budget(self):
        result, selected, scores = policy.play(self.public, {}, "none", {})
        self.assertFalse(any(selected))
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        for value, bound in zip(scores["gain"], scores["uncertainty"], strict=True):
            self.assertLessEqual(value, bound + 1e-12)


if __name__ == "__main__":
    unittest.main()
