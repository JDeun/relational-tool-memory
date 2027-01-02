"""Check trial namespace isolation and the registered timing and cause assignments."""

import dataclasses
import unittest
from unittest.mock import patch

import rtm_trust_fresh as trial


class Fresh(unittest.TestCase):
    def test_namespace(self):
        self.assertEqual(len(set(trial.FAMILIES.values())), 4)
        self.assertEqual(
            tuple(trial.FAMILIES.values()), tuple(trial.old.FAMILIES.values())
        )
        self.assertFalse(set(trial.VERSIONS) & set(trial.old.VERSIONS))
        before = (
            trial.rep.families,
            trial.rep.__file__,
            trial.provider.excursion,
            trial.provider.faulty_channel,
        )
        for i, v in enumerate(trial.VERSIONS):
            with trial.active(v):
                self.assertIs(trial.rep.families, trial.FAMILIES)
                with patch.object(
                    trial.provider,
                    "fixture",
                    dataclasses.replace(trial.provider.fixture, run=795),
                ):
                    for j in range(8):
                        self.assertEqual(
                            sum(
                                trial.provider.faulty_channel(s, j)
                                for s in trial.provider.SPLITS
                            ),
                            1,
                        )
                        for scope in ("test", "other"):
                            observed = trial.provider.excursion(scope, j)
                            self.assertEqual(
                                observed,
                                trial.old.excursion(trial.old.VERSIONS[i], scope, j),
                            )
                            start, end, _ = observed
                            if i >= 4:
                                self.assertTrue(
                                    (2 <= start <= 7 or 38 <= start <= 43)
                                    and 5 <= end - start <= 15
                                )
                with patch.object(
                    trial.provider,
                    "fixture",
                    dataclasses.replace(trial.provider.fixture, run=796),
                ):
                    self.assertFalse(
                        any(
                            trial.provider.faulty_channel(s, 0)
                            for s in trial.provider.SPLITS
                        )
                    )
            self.assertEqual(
                (
                    trial.rep.families,
                    trial.rep.__file__,
                    trial.provider.excursion,
                    trial.provider.faulty_channel,
                ),
                before,
            )
