"""Check temporary trust against independent end-to-end filtering."""

import unittest

import numpy as np
import rtm_trust_blocks as blocks
import rtm_trust_blocks_score as score
import rtm_trust_restart as study


class TrustIntervals(unittest.TestCase):
    def test_precision_of_each_parent(self):
        x = np.float32(0.035)
        direct = blocks.aligned_signal(None, x.item())
        internal = blocks.aligned_signal("olmo-1b", x.item())
        self.assertAlmostEqual(np.exp(16 * direct), float(np.exp(16 * x)), places=14)
        self.assertEqual(internal, x.item())
        self.assertGreater(abs(direct - internal), 1e-10)
        self.assertEqual(blocks.aligned_signal("olmo-1b", 1 / 3), 1 / 3)

    def test_condition_and_recombine(self):
        rng = np.random.default_rng(1231)
        f, p = rng.dirichlet(np.ones(4), 2)
        h = rng.uniform(0.01, 0.05, (2, 64))
        rows = []
        for t in range(64):
            x = rng.uniform(0.01, 0.12, (4, 4))
            obs = x.copy()
            if t % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, x, 1, None if t % 2 else 1))
        args = f, p, rows, 0.05
        ledger = dict.fromkeys(range(6, 64, 8), 1)
        filter_age = study.plan.policy.age.filter_age
        ref = filter_age(f, p, rows, ledger, 0.05, h[None])[0]
        for cut in blocks.CUTS:
            part = blocks.block(
                args,
                h,
                {"steps": list(ledger), "replies": list(ledger.values()), "joint": ref},
                cut,
            )
            self.assertEqual(part["stop"], 6)
            for s in (-1.0, -0.01, 0.0, 0.06, 1.0):
                tilted = study.surf.test.tilt(h, s, cut)
                full = filter_age(f, p, rows, ledger, 0.05, tilted[None])[0]
                for expire in (True, False):
                    expected = full[cut : cut + 16].copy()
                    if expire:
                        expected[6:] = ref[cut + 6 : cut + 16]
                    current = blocks.shifted(part, s, expire)
                    np.testing.assert_allclose(current, expected, rtol=0, atol=1e-10)
                    prediction = study.surf.predict(score.curve(part, expire), 16 * s)
                    np.testing.assert_allclose(
                        prediction, expected[:, :, 1].sum(1), rtol=0, atol=1e-10
                    )

    def test_revert_on_confirmation(self):
        self.assertEqual(study.first([3, 12, 31]), 64)
        self.assertEqual(study.first([3, 12, 32]), 32)
        tables = {
            "32": {"steps": [32], "p": [0.33] * 32},
            "40": {"steps": [40], "p": [0.66] * 32},
        }
        node = {
            "curve": np.tile(np.eye(2), (32, 1, 1)),
            "steps": [40],
            "ranges": [(-16.0, 16.0)],
        }
        for rule in study.RULES:
            part = study.curves([node], tables, rule, [32])[0]
            pred = study.surf.predict(part["curve"], 0.1)
            if rule == "earlier":
                np.testing.assert_allclose(pred, 0.33)
            else:
                np.testing.assert_allclose(pred[:8], 1 / (1 + np.exp(-0.1)))
                np.testing.assert_allclose(pred[8:], 0.66)
