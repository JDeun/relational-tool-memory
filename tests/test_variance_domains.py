"""Dry checks of the unseen timing study without collecting observations."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("numpy", "torch", "rtm_carry_online_budget_variance_inputs")
)
if READY:
    import rtm_carry_online_budget_variance_inputs as inputs

    panel = inputs.panels
    study = panel.domains


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestVarianceDomains(unittest.TestCase):
    def test_disjoint_versions_and_paths(self):
        self.assertEqual(inputs.SEEDS, tuple(range(523301, 523305)))
        self.assertEqual(tuple(study.VERSIONS), tuple(range(5197, 5229)))
        self.assertFalse(set(study.VERSIONS) & set(panel.earlier.domains.VERSIONS))
        for i in range(4):
            p = panel.panel(i)
            self.assertEqual(len(p.fresh.VERSIONS), 8)
            self.assertEqual(
                p.PATH.name, f"rtm-autoresearch-{5229 + i}-observations.json.gz"
            )
            self.assertEqual(
                inputs.path(i).name,
                f"rtm-autoresearch-{5233 + i}-replication-inputs.npz",
            )

    def test_shift_and_fault_are_reproducible(self):
        with (
            patch.object(study.old, "BASE", return_value=(2, 7, 8)),
            patch.object(study.provider, "fixture", SimpleNamespace(run=795)),
        ):
            seen = set()
            for i in range(4):
                for j, v in enumerate(study.versions(i)):
                    for g in range(32):
                        t = study.excursion(v, "unit", g)
                        self.assertEqual(t, study.excursion(v, "unit", g))
                        self.assertEqual(
                            sum(study.fault(v, s, g) for s in study.provider.SPLITS), 1
                        )
                        if j < 4:
                            self.assertEqual(t, (2, 7, 8))
                        else:
                            a, b, c = t
                            self.assertIn(a, [19, 20, 21, 22, 40, 41, 42, 43])
                            self.assertEqual(c, 8)
                            seen.add(b - a)
            self.assertEqual(seen, {1, 4, 9, 12})
