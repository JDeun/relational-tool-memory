"""Check fixed readers, mean bypasses and the protected holdout boundary."""

import importlib.util
import unittest
from unittest.mock import patch

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("numpy", "torch", "rtm_carry_online_budget_variance_trial")
)
if READY:
    import rtm_carry_online_budget_variance_trial as trial
    import torch

    f = trial.forecast


@unittest.skipUnless(READY, "Requires the RTM evaluation environment")
class TestVarianceForecasts(unittest.TestCase):
    def test_new_panels_share_frozen_table(self):
        a = f.coefficients(0)
        b = f.coefficients(3)
        self.assertEqual(len(a), 30)
        for key, (reader, cuts, logits) in a.items():
            self.assertEqual(reader, b[key][0])
            self.assertTrue(torch.equal(cuts, b[key][1]))
            self.assertTrue(torch.equal(logits, b[key][2]))
            if key[1].endswith("Mean"):
                self.assertTrue((logits == logits[:, :1]).all())
        for i in range(3):
            self.assertEqual(a[i, "off"][0], "relationOff")
            self.assertEqual(a[i, "internal"][0], "internal")
            self.assertTrue(torch.equal(a[i, "off"][2], a[i, "internal"][2]))

    def test_tampering_rejected_before_use(self):
        for name in ("LOCK", "CUT_LOCK"):
            with patch.object(f, name, "invalid"), self.assertRaises(AssertionError):
                f.coefficients(0)

    def test_seal_covers_tables_and_excludes_new_labels(self):
        required = trial.seal.required()
        self.assertTrue({f.WEIGHTS.resolve(), f.BOUNDARIES.resolve()} <= required)
        for v in trial.fresh.VERSIONS:
            self.assertNotIn(trial.seal.target(v).resolve(), required)
        self.assertEqual(len(f.CANDIDATES) * 4 * (len(f.METHODS) - 1), 144)
        self.assertEqual(f.SEEDS, (526401, 526402))
