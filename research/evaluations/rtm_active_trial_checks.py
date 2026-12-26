"""Reproduce the two signed audits and test the mathematical controls."""

import json
import unittest
from pathlib import Path

import rtm_active_internal_memory as plan
import rtm_active_internal_trial as active
import rtm_early_revision_transfer as early
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_shift_evidence as shift
import torch

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

ROOT = Path("research/results")


def stored(name):
    return json.loads((ROOT / f"rtm-autoresearch-{name}.json").read_bytes())


class ActiveMemoryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.weights = RevisionWeights.load(plan.WEIGHTS)

    def test_variance_reduction(self):
        generator = torch.Generator().manual_seed(684)
        for _ in range(50):
            masses = torch.randn(16, dtype=torch.float64, generator=generator).softmax(-1).tolist()
            q = plan.marginal(masses)
            for _, p, pair in plan.options({"options": [0, 1, 2], "masses": masses}):
                low, high = map(plan.marginal, pair)
                self.assertAlmostEqual(q, p * high + (1 - p) * low)
                reduced = q * (1 - q) - (1 - p) * low * (1 - low) - p * high * (1 - high)
                self.assertAlmostEqual(plan.gain(p, low, high), reduced)

    def test_prior_likelihood(self):
        first, second = early.histories(679)[:2]
        w = self.weights
        counts = w.posterior(second[0]) * 24
        post = dict(shift.candidates(w, first[0][:1], counts))
        # Rebuild the prior directly, compare with conditioning from the old posterior.
        for index in range(3):
            new_prior = (counts[index] + w.prior) / 25
            updated = RevisionWeights(w.models, new_prior, w.digest)
            torch.testing.assert_close(updated.posterior(first[0][:1])[index], post["transfer1"][index])
            mixture = RevisionWeights(w.models, (new_prior + 4 * w.prior) / 5, w.digest)
            torch.testing.assert_close(mixture.posterior(first[0][:1])[index], post["mix1over4"][index])

    def test_active_receipts(self):
        trial.select_fixture(685)
        tape = fresh.read(ROOT / "rtm-autoresearch-685-active-evidence.json.gz")
        sealed = tape["sealed"]
        self.assertEqual(tape["seal"], stored("685-probe-commitment")["commitment"])
        self.assertEqual(sealed["policySeal"], stored("685-select-commitment")["commitment"])
        proofs = [fresh.read(ROOT / f"rtm-autoresearch-684-active/dev-{name}.json.gz") for name in plan.MODELS]
        policies = sealed["policies"]
        actual = active.decision(policies["data"], self.weights, proofs, policies["proofs"])
        for key in ("selection", "arms", "decisions"):
            self.assertEqual(actual[key], policies[key])
        self.assertEqual(actual["selection"], stored("684-active"))
        self.assertEqual(active.audit(tape, self.weights), stored("685-active"))
        sealed["records"][0]["forecasts"]["internal"] += 0.01
        with self.assertRaises(AssertionError):
            active.verify(sealed, self.weights)

    def test_one_pair_receipts(self):
        trial.select_fixture(689)
        tape = fresh.read(ROOT / "rtm-autoresearch-689-early-evidence.json.gz")
        commitment = stored("689-forecast-commitment")
        self.assertEqual(tape["seal"], commitment["commitment"])
        self.assertEqual(digest(one.verified(tape["sealed"], self.weights)), commitment["forecasts"])
        self.assertEqual(one.audit(tape, self.weights), stored("689-early"))
        tape["sealed"]["data"]["cases"][0]["transfer1"][0] += 0.01
        with self.assertRaises(AssertionError):
            one.verified(tape["sealed"], self.weights)


if __name__ == "__main__":
    unittest.main()
