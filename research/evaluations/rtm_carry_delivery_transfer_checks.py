"""R1929. Test paired statistics, scoring direction and masked receipt routing without targets."""

import unittest

import numpy as np
import rtm_carry_delivery_transfer as run


class TransferTests(unittest.TestCase):
    def test_block_draws(self):
        counts = run.draws(192901)
        np.testing.assert_array_equal(
            counts.reshape(-1, 4, 32).sum(2), np.full((50000, 4), 32)
        )
        m = np.zeros((128, 64), bool)
        x = np.full(m.shape, 0.25)
        self.assertIsNone(run.effect(x, m, counts)["mean"])
        m[::2, :8] = True
        x[~m] = -4
        est = run.effect(x, m, counts)
        self.assertEqual(est["n"], 512)
        self.assertEqual(est["bounds"], [0.25, 0.25])

    def test_cost_direction_and_gates(self):
        risk = np.full((8, 20, 128, 64), 0.2)
        flags = np.zeros((8, 17, 128))
        risk[:, run.seal.PRIMARY] = 0.19
        flags[:, 1] = 0.25
        risk[:, 1] = 0.21
        steps = np.tile(np.arange(8), (128, 1))
        phases = np.broadcast_to(1 + np.arange(64) % 4, (128, 64))
        matched = np.arange(128) % 2 == 0
        report = run.grade(risk, flags, steps, phases, matched, ~matched, 192902)
        self.assertTrue(report["pass"] and report["replicated"])
        self.assertAlmostEqual(report["secondary"]["impactImmediateGain"]["mean"], 0.01)
        self.assertAlmostEqual(report["secondary"]["likelyDetectionGain"]["mean"], 0.25)
        self.assertEqual(report["cases"]["mixture"]["gain"]["impact"]["n"], 128 * 61)
        self.assertEqual(report["protected"]["unmatched"]["n"], 64 * 61)

    def test_prefix_no_future(self):
        # With the same first four bits the action and the current lookup cannot depend on later flips.
        steps = np.arange(8)
        lengths = 2 ** np.minimum(8, np.arange(64) + 1)
        k = int(lengths.sum())
        posterior = np.zeros((4, 2, k))
        posterior[:, 1, 14:] = 1
        choices = np.broadcast_to(np.arange(16) % 4, (17, 1, 16))
        base = {
            "steps": steps[None],
            "original": [37],
            "offsets": [0, k],
            "predictions": np.zeros((8, k)),
        }
        doc = {
            "location": np.arange(14, 30)[None],
            "predictions": posterior,
            "choice": choices,
        }
        out, _, selected, flags = run.seal.review.actions(doc, base, 0)
        for x in (selected, flags, out[:, :, 3]):
            self.assertFalse(np.ptp(x.reshape(17, 16, 16), axis=1).any())
        np.testing.assert_array_equal(flags, out[:, :, 3])
        np.testing.assert_array_equal(flags[0], (np.arange(256) >> selected[0]) & 1)
