"""Independent reference checks on the stream, including correction by witness ID."""

import unittest
from itertools import product

import rtm_competing_causes as causes
import rtm_confirmation_trial as confirmation
import rtm_noisy_confirmation as noisy
import torch


class CauseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        weights = causes.budget.decoder.RevisionWeights.load(causes.budget.decoder.plan.WEIGHTS)
        archive = causes.budget.fresh.read(
            causes.Path("research/results/rtm-autoresearch-729-budget-evidence.json.gz")
        )
        causes.trial.select_fixture(729)
        cls.source, cls.inputs, cls.direct = causes.primary(weights, archive["sealed"]["data"]["groups"]["729"][0])

    def test_single_step_enumeration(self):
        rng = torch.Generator().manual_seed(735)
        first = torch.tensor([0.4, 0.6], dtype=torch.float64)
        prior = first.flip(0)
        for reply in (None, 0, 1):
            model = causes.Filter(first, prior)
            raw = torch.rand(2, 16, generator=rng, dtype=torch.float64).softmax(1)
            model.observe(raw, raw)
            model.finish(1, None, None)
            table = raw * ((torch.arange(16) & 2) == 2)
            mass = model.observe(table, raw)
            updated, fault, changed = model.finish(1, 1, reply)
            expected = torch.zeros_like(mass)
            by_kind = [0.0, 0.0, 0.0]
            for a, b in product(range(2), repeat=2):
                for kind, weight in enumerate((1 - 1 / 128, 1 / 256, 1 / 256)):
                    index = a if kind == 0 else b
                    p = first[a] * prior[b] * weight
                    conditional = table[index] if kind != 2 else table[index].sum() * raw[a]
                    if reply is not None:
                        conditional = conditional * (((torch.arange(16) >> 1) & 1) == reply)
                    expected += p * conditional
                    by_kind[kind] += float(p * conditional.sum())
            torch.testing.assert_close(updated, expected / expected.sum(), atol=1e-12, rtol=0)
            self.assertAlmostEqual(changed, by_kind[1] / sum(by_kind))
            self.assertAlmostEqual(fault, by_kind[2] / sum(by_kind))
            if reply == 0:
                self.assertAlmostEqual(fault, 1.0)

    def test_causal_restore(self):
        # A deliberately corrupted confirmation cannot change earlier predictions.
        indices = list(self.source.visible)[8:16]
        lookup = {i: self.source.visible[i] for i in indices}

        def replay():
            return causes.replay(self.inputs, "random", lookup=lookup.__getitem__, random_set=set(range(8, 16)))[0]

        clean = replay()
        key = indices[2]
        lookup[key] ^= 1
        bad = replay()
        self.assertAlmostEqual(bad[key][1], 1)
        self.assertTrue(all(torch.equal(clean[i][0], bad[i][0]) for i in range(key)))
        self.assertFalse(torch.equal(clean[key][0], bad[key][0]))
        lookup[key] ^= 1
        restored = replay()
        self.assertTrue(all(torch.equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(clean, restored, strict=True)))
        initial = causes.replay(self.inputs, share=0)[0]
        torch.testing.assert_close(
            torch.stack([row[0][1::2].sum() for row in initial]), self.direct, atol=1e-12, rtol=0
        )

    def test_noise_limits_and_expected_gain(self):
        _, _, rows = self.inputs
        lookup = {i: v for i, v in list(self.source.visible.items())[1:9]}
        from functools import partial

        replay = noisy.restore.replay_fixed
        clean = replay(self.inputs, lookup)
        no_info = replay(self.inputs, {})
        torch.testing.assert_close(
            clean, replay(self.inputs, lookup, partial(noisy.NoisyFilter, error=0)), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            no_info, replay(self.inputs, lookup, partial(noisy.NoisyFilter, error=0.5)), rtol=0, atol=1e-12
        )
        for i in lookup:
            mass = no_info[i, :16]
            point = rows[i][2]
            self.assertAlmostEqual(noisy.value(mass, point, 0.5), 0.0)
            self.assertAlmostEqual(noisy.value(mass, point, 0), causes.value(mass, point))
            self.assertLessEqual(noisy.value(mass, point, 0.05), causes.value(mass, point) + 1e-12)

    def test_isolated_selection(self):
        def choose(lookup):
            return causes.replay(self.inputs, "select", lookup=lookup, costs=confirmation.costs())

        original, picks, _ = choose(self.source.visible.__getitem__)
        isolated, again, _ = choose(picks.__getitem__)
        self.assertEqual(picks, again)
        self.assertEqual(len(again), 8)
        self.assertTrue(all(torch.equal(x[0], y[0]) for x, y in zip(original, isolated, strict=True)))


if __name__ == "__main__":
    unittest.main()
