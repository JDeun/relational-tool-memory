"""End-to-end check on an unregistered artificial batch."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_seam_audit as audit
    import rtm_repair_memodaydory_seam_run as run
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class SeamRunTests(unittest.TestCase):
    def test_compare_and_detect_damage(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 817031)
        rng = np.random.default_rng(76)
        t = {
            "answer": rng.normal(size=(4, 8)) * 0.2,
            "relation": rng.normal(size=(4, 16)),
            "p0_v": np.eye(8)[:3],
            "p0_slope": np.array(0.5),
            "p0_coefs": np.ones((3, 2)) * 0.25,
        }
        self.enterContext(patch.object(run.core, "YN", (1, 2)))
        self.enterContext(patch.object(run, "REPEATS", 1))
        z = run.measure(cfg, w, [(ids, loc)], 0, t, np.random.default_rng(77))

        def read():
            return audit.summarize(
                z,
                "float32",
                np.array([ids.shape[1]]),
                run.prev.PLANS[0],
                np.random.default_rng(77),
            )

        stats = read()
        for arm, item in stats.items():
            with self.subTest(arm=arm):
                self.assertTrue(item["equalBits"])
                self.assertEqual(item["entryMaximum"], ids.shape[1] * 8 * 8 * 4)
                # The baseline keeps its softplus(scale) vector alive even after
                # recurrence. The predeclared zero after layer 37 must fail.
                self.assertFalse(item["entryMatches"])
                self.assertEqual(
                    item["entryDisagreements"], [[0, j] for j in range(38, 52)]
                )
                self.assertEqual(item["suffixSavings"], [8 * 4])
        z["final"][0, 0, 1, 0] += 1.0
        self.assertFalse(read()["signed"]["equalBits"])
        z["live_entry"][0, 0, 15] += 4
        self.assertIn([0, 15], read()["base"]["entryDisagreements"])
        z["order"][0, 0] = z["order"][0, 0, ::-1].copy()
        with self.assertRaisesRegex(ValueError, "timing schedule"):
            read()
