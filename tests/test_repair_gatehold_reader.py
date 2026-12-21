"""Synthetic checks for the pre-score lock and the two held question roles."""

import unittest

import numpy as np
import rtm_repair_gatehold_freeze as lock
import rtm_repair_gatehold_policy as policy
import rtm_repair_gatehold_score as score


class ReaderFreeze(unittest.TestCase):
    @staticmethod
    def packet():
        rng = np.random.default_rng(14)
        logits = rng.normal(size=(8, 2, 48, 2, 2))
        d = logits[..., 0] - logits[..., 1]
        base = (d[..., 0] - d[..., 1]) / 2
        v = np.broadcast_to(
            base[..., None, None, None], (2, 7, 8, 2, 48, 4, 2, 16)
        ).copy()
        return {"logits": logits.reshape(-1, 2)}, {
            "margin": v,
            "zero": base,
            "live": np.tile([24, 1e-5], (6, 1)),
            "timing": np.zeros((2, 16, 5)),
        }

    def test_tamper(self):
        p, r = self.packet()
        np.testing.assert_array_equal(lock.check(p, r), np.sign(r["margin"]))
        r["margin"][1, 6, 0, 0, 0, 2, 1, 7] += 1
        with self.assertRaises(AssertionError):
            lock.check(p, r)
        r["live"][0, 1] = 0.01
        with self.assertRaises(ValueError):
            lock.check(p, r)

    def test_role_and_gate(self):
        v = np.ones((2, 7, 8, 2, 48, 4, 2, 16), np.int8)
        v[:, 1] *= -1
        gates = np.zeros((5, 8, 2, 48), bool)
        gates[0, :, 0] = True
        gates[1, :, 1] = True
        gates[3] = True
        priority = np.ones(48, int)
        truth = np.ones((8, 48), int)
        truth[4:] = -1
        edge = -np.ones((48, 4, 2, 16))
        out = score.metrics(v, gates, edge, truth, priority)
        self.assertEqual(out.shape, (2, 5, 7, 8, 4, 2, 16, 4))
        np.testing.assert_allclose(out[:, 0, 1, ..., 0], 0.8275)
        np.testing.assert_allclose(out[:, 1, 1, ..., 0], 0.4)
        np.testing.assert_array_equal(out[:, 0, 1, ..., 1], 0)
        np.testing.assert_array_equal(out[:, 1, 1, :4, ..., 1], 1)
        np.testing.assert_array_equal(out[:, 1, 1, 4:, ..., 1], 0)
        np.testing.assert_array_equal(out[:, 1, 1, 4:, ..., 2], 1)
        np.testing.assert_array_equal(out[:, 0, 1, ..., 3], 0)

    def test_raw_order_and_task_veto(self):
        r = np.random.default_rng(9)
        a = {
            "trainIndex": np.arange(48),
            "trainY": np.tile([1, -1], 24),
            "question": [str(i) for i in range(104)],
            "row": np.tile(np.arange(48, 80), 24),
            "ordinaryIndex": np.arange(80, 104),
        }
        packet = {
            "ask_" + k: r.normal(size=(104, 2, 3))
            for k in ("middle", "residual", "mlpInput")
        }
        packet["middle_mean"] = r.normal(size=(768, 9))
        packet["ask_logits"] = np.tile([[3.0, 2.0], [1.0, 4.0]], (104, 1, 1))
        out = policy.decisions(a, packet, r.normal(size=(120, 9)), np.zeros(24))
        np.testing.assert_array_equal(out["scores"][2], 2)
        np.testing.assert_array_equal(out["active"][2].ravel(), out["task"] > 0)
        np.testing.assert_array_equal(out["ordinary"][:3], False)
        np.testing.assert_array_equal(out["ordinary"][3], True)
        np.testing.assert_array_equal(out["ordinary"][4], False)


if __name__ == "__main__":
    unittest.main()
