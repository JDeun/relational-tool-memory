import unittest

import numpy as np
import rtm_repair_impulse_decision as d
import rtm_repair_impulse_policy as m
import rtm_repair_impulse_run as run
import rtm_repair_impulse_verify as verifier


class ImpulseTests(unittest.TestCase):
    def test_affine_effect_is_exact_tangent(self):
        rng = np.random.default_rng(683501)
        p = rng.random((2, 48))
        g = rng.normal(size=(96, 2, 2, 2, 12))
        groups = np.arange(48).reshape(12, 4)
        data = {
            "p": p,
            "groups": groups,
            "index": np.repeat(groups, 4, axis=0),
            "middle": p,
            "contrast": p,
            "restoredP": p.copy(),
            "badP": 1 - p,
        }
        packet = run.learn(g.reshape(384, 2, 12), data, 0)
        packet["base"] = rng.normal(size=(96, 2, 2, 2))
        packet["gradient"] = g
        dv = 0.05 * packet["coef"] / np.linalg.norm(packet["coef"])
        delta = np.sum(g[48:] * dv, axis=(-1, -2))
        signed = np.repeat(packet["base"][48:, ..., None, :], 2, axis=-2)
        signed[..., 0, 0] += delta
        signed[..., 1, 0] -= delta
        packet["signed"] = signed
        actual = m.read(data, packet, 0)
        ref = verifier.fit(packet, p[0], groups, packet["base"])
        np.testing.assert_allclose(actual["z"], actual["approx"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual["z"], ref["internal"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual["approx"], ref["tangent"], atol=1e-12, rtol=0)
        packet["signed"][:, :, 0, 0, 0] += 0.01
        diff = m.read(data, packet, 0)
        np.testing.assert_allclose(diff["z"], actual["z"], atol=1e-12, rtol=0)

    def test_correction_and_separation(self):
        h = np.zeros((48, 2, 2, 16, 2, 2))
        h[..., 0, 0] = 1
        h[..., 1, 1] = 0.2
        p = np.full((2, 12, 48), 0.5)
        u = m.choose(p, h)
        self.assertTrue((u[:, 8] == 1).all())
        self.assertTrue((u[:, 9:11] == -1).all())
        self.assertTrue((u[:, 11] == u[:, 0]).all())
        np.testing.assert_array_equal(u, verifier.actions(h, p))

    def test_decision_limits(self):
        u = np.ones((2, 12, 48, 2, 2, 16), dtype=np.int8)
        u[:, 1:8] = -1
        z = np.zeros((2, 48))
        vote = {"choice": u, "z": z, "approx": z}
        score = {
            "pairs": np.arange(48).reshape(6, 2, 2, 2),
            "hit": np.ones((2, 12, 48)),
            "path": 0.61375 + u * 0.2,
        }
        out = d.summarize(score, vote)
        self.assertTrue(out["screen"])
        score["path"][:, 1] = score["path"][:, 0]
        u[:, 1] = 1
        self.assertFalse(d.summarize(score, vote)["screen"])
        score["path"][:, 1] = 0.5
        with self.assertRaises(ValueError):
            d.summarize(score, vote)
