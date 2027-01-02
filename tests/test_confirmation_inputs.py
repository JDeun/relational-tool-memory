import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_domains as d
import rtm_carry_online_budget_confirmation_duration as duration
import rtm_carry_online_budget_confirmation_inputs as inputs
import rtm_carry_online_budget_confirmation_panel as panels
import rtm_carry_online_budget_confirmation_predict as pred


class RegisteredTrial(unittest.TestCase):
    def test_fresh_versions(self):
        self.assertEqual(tuple(range(5400, 5432)), d.VERSIONS)
        self.assertTrue(set(d.VERSIONS).isdisjoint(panels.earlier.domains.VERSIONS))
        self.assertEqual(inputs.SEEDS, tuple(range(543601, 543605)))
        paths = set()
        for i in range(4):
            self.assertEqual(d.versions(i), panels.panel(i).fresh.VERSIONS)
            self.assertEqual(len({d.FAMILIES[v] for v in d.versions(i)[:4]}), 4)
            self.assertEqual(
                [d.FAMILIES[v] for v in d.versions(i)[:4]],
                [d.FAMILIES[v] for v in d.versions(i)[4:]],
            )
            old = panels.earlier.panel(i).PATH
            self.assertEqual(pred.sha(old), panels.LOCKS[i])
            paths.update(
                [
                    panels.panel(i).PATH,
                    inputs.path(i),
                    pred.crossed(i),
                    pred.output(i),
                    duration.value.path(i),
                    duration.path(i),
                ]
            )
        self.assertEqual(len(paths), 24)
        self.assertEqual(duration.value.REG, d.REG)

    def test_shift_and_complement(self):
        for v in d.VERSIONS:
            with (
                patch.object(d.old, "BASE", return_value=(5, 14, 1)),
                patch.object(d.provider, "fixture", SimpleNamespace(run=795)),
            ):
                for group in range(8):
                    a, b, x = d.excursion(v, "test", group)
                    self.assertEqual((a, b, x), d.excursion(v, "test", group))
                    if (v - 5400) % 8 < 4:
                        self.assertEqual((a, b), (5, 14))
                    else:
                        self.assertTrue(12 <= a <= 15 or 37 <= a <= 40)
                        self.assertIn(b - a, (2, 5, 10, 15))
                    self.assertEqual(
                        sum(d.fault(v, s, group) for s in d.provider.SPLITS), 1
                    )
            with (
                patch.object(d.old, "BASE", return_value=(5, 14, 1)),
                patch.object(d.provider, "fixture", SimpleNamespace(run=796)),
            ):
                self.assertEqual(d.excursion(v, "test", 0), (5, 14, 1))
                self.assertFalse(any(d.fault(v, s, 0) for s in d.provider.SPLITS))

    def test_input_replay(self):
        for seed in inputs.SEEDS:
            v = inputs.shared.trial.old.data.sample(256, seed)
            np.testing.assert_array_equal(
                v, inputs.shared.trial.old.data.sample(256, seed)
            )
            self.assertEqual(v.shape, (256, 9))
