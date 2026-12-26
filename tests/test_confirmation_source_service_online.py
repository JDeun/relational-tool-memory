import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_online as online


def synthetic(n=120):
    i = np.arange(n)
    p = np.empty((n, 2, 3, len(online.ARMS), 3))
    p[:] = [0, 0.5, 0.5]
    q = p.copy()
    for arm in ("hidden", "wrongPeer", "restored"):
        p[..., online.ARMS.index(arm), :] = [0, 1, 0]
        q[..., online.ARMS.index(arm), :] = [0, 0, 1]
    return {
        "probs": p,
        "y": np.where(i < n // 2, 1, 2),
        "start": i * 3600,
        "duration": i + 1,
        "ids": 1000 + i,
        "pr": i % 2 == 1,
        "trust_use": i >= n // 2,
    }, q


class ServiceOnline(unittest.TestCase):
    def test_finish_order_ties_and_strict_window(self):
        # Deliberately unordered requests. The first 19 finish together at 100.
        start = np.r_[np.arange(19)[::-1], 100, 101, 80]
        duration = np.r_[100 - start[:19], 2, 2, 90]
        ids = np.r_[np.arange(19)[::-1], 20, 21, 22]
        end, rows = online._history(start, duration, ids)
        np.testing.assert_array_equal(end[:19], 100)
        np.testing.assert_array_equal(rows[19], -1)
        np.testing.assert_array_equal(ids[rows[20]], np.arange(18, 2, -1))
        np.testing.assert_array_equal(rows[21], -1)

    def test_cold_start_cap_and_per_arm_weights(self):
        v, q = synthetic(22)
        v["probs"][:, 0, 1, 3] = [0, 0.75, 0.25]
        q[:, 0, 1, 3] = [0, 0.7, 0.3]
        doc, raw = online.summarize(v, q)
        weights = raw["weights"][..., -1]
        np.testing.assert_array_equal(weights[:4], 0.5)
        self.assertEqual(weights[4, 0, 0, 0], 1)
        self.assertAlmostEqual(weights[4, 0, 1, 3], 0.5 + (0.3**2 - 0.25**2) / 0.1)
        self.assertEqual(weights[4, 1, 1, 3], 0.5)
        self.assertEqual(weights[19, 0, 0, 0], 0.5)
        self.assertEqual(weights[20, 0, 0, 0], 0)
        np.testing.assert_array_equal(raw["history"][20], np.arange(19, 3, -1))
        np.testing.assert_array_equal(raw["mixed"][..., 0, :], q)
        np.testing.assert_array_equal(raw["mixed"][..., 1, :], (v["probs"] + q) / 2)
        np.testing.assert_array_equal(raw["mixed"][..., 2, :], v["probs"])
        self.assertFalse(doc["eligible"])
        self.assertFalse(raw["passed"].any())

    def test_delayed_feedback_and_recomputed_checks(self):
        v, q = synthetic(12)
        v["duration"][0] = v["start"][5]
        v["probs"][:, :, :, 1] = [0.5, 0.5, 0]
        q[:, :, :, 1] = [0, 0, 1]
        _, raw = online.summarize(v, q)
        np.testing.assert_array_equal(raw["values"][0, 0, 0, 1, :, 3], [0, 1, 0, 0, 1])
        np.testing.assert_array_equal(raw["advantage"][:6, 0, 0, 1], 1)
        self.assertNotIn(0, raw["history"][5])
        self.assertIn(0, raw["history"][6])
        v["y"][0] = 2
        v["y"][5:] = 2
        _, changed = online.summarize(v, q)
        np.testing.assert_array_equal(raw["weights"][:6], changed["weights"][:6])
        np.testing.assert_array_equal(raw["mixed"][:6], changed["mixed"][:6])
        self.assertFalse(np.array_equal(raw["weights"][7:], changed["weights"][7:]))

    def test_group_fields_bootstrap_and_decisions(self):
        v, q = synthetic()
        doc, raw = online.summarize(v, q)
        self.assertTrue(doc["eligible"])
        self.assertTrue(doc["passPractical"])
        self.assertTrue(doc["passUnique"])
        self.assertTrue(doc["passBoth"])
        self.assertEqual(doc["counts"], [120, 60, 60])
        self.assertEqual(raw["means"].shape, (3, 2, 3, 16, 5, 6))
        self.assertEqual(raw["gateCounts"].shape, (3, 2, 3, 16, 5, 3))
        for i, mask in enumerate((v["start"] >= 0, ~v["pr"], v["pr"])):
            np.testing.assert_array_equal(raw["gateCounts"][i].sum(axis=-1), mask.sum())
            np.testing.assert_allclose(
                raw["means"][i], raw["values"][mask].mean(axis=0)
            )
        np.testing.assert_array_equal(raw["gateCounts"][0, 0, 0, 0, 4], [51, 5, 64])
        delta = raw["values"][:, 0, 0, 0, 1, 0] - raw["values"][:, 0, 0, 0, 4, 0]
        np.testing.assert_allclose(
            raw["interval"][0, 0, 0, 1], online.loss.bootstrap(delta, v["start"])
        )
        self.assertTrue(all(np.isfinite(v).all() for v in raw.values()))
        json.dumps(doc, allow_nan=False)
        # Equal performance in one mandatory cell vetoes the internal claim.
        j = online.ARMS.index("knn64")
        for probs in (v["probs"], q):
            probs[:, 1, 2, j] = probs[:, 1, 2, 0]
        modified, result = online.summarize(v, q)
        self.assertTrue(modified["passPractical"])
        self.assertFalse(modified["passUnique"])
        self.assertFalse(modified["passBoth"])
        self.assertEqual(result["unique"].sum(), 5)

    def test_bad_inputs_and_consistency(self):
        v, q = synthetic(8)
        for k in v:
            with self.assertRaises(ValueError):
                online.summarize({**v, k: v[k][:-1]}, q)
        with self.assertRaises(ValueError):
            online.summarize({**v, "ids": np.zeros(8, dtype=int)}, q)
        with self.assertRaises(ValueError):
            online.summarize({**v, "duration": np.zeros(8, dtype=int)}, q)
        for name in ("frequency", "wrongPeer", "restored"):
            bad = q.copy()
            bad[0, 0, 0, online.ARMS.index(name)] = [0, 1, 0]
            with self.assertRaises(AssertionError):
                online.summarize(v, bad)
