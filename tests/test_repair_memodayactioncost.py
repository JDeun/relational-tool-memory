"""Synthetic paired tenant outcomes and independent nanosecond clock checks."""

import unittest

import numpy as np
import rtm_repair_memodayactioncost_measure as data
import rtm_repair_memodayactioncost_score as score
import rtm_repair_memodayactioncost_verify as audit


def fixture(variable=False):
    # The report meaning is independent of which tenant receives it.
    labels = (np.arange(64)[:, None] + np.arange(4)) % 2
    sign = np.tile(np.repeat([1, -1], 2), 16)
    direction = np.tile(np.stack([sign, -sign]), (3, 1, 1))
    direction[1, :, :32] *= -1
    reference = np.zeros((3, 8, 2, 64, 4), float)
    reference[:, 1] = direction[..., None] * (2 * labels - 1)
    reference[:, 5] = reference[:, 1]
    # Direct misses one report per language for both tenants.
    reference[:, 5, :, :, 0] *= -1
    # Erasure returns the same action to both tenants.
    reference[:, 0] = 2 * labels - 1
    policy = {"scores": reference, "direction": direction}

    order = data.schedule()
    ticks = np.empty((32, 2, 3, 2, 2), np.int64)
    scores = np.empty((32, 2, 3, 2, 4))
    cursor = np.array([10**16, 10**15], np.int64)
    for i, tenant, *arms in order:
        for arm in arms:
            if variable:
                wall = 10 if arm != 1 else (1 if i < 16 else 15)
                cpu = 2 * wall
            else:
                wall, cpu = ((6, 14), (6, 18), (4, 12))[arm]
            start = cursor.copy()
            cursor += np.array([wall, cpu]) * 1_000_000
            ticks[i, tenant, arm] = np.stack([start, cursor], axis=-1)
            cursor += 1000
            scores[i, tenant, arm] = reference[
                0, (1, 5, 0)[arm], tenant, 2 * i : 2 * i + 2
            ]
    raw = {
        "scores": scores,
        "order": order,
        "ticks": ticks,
        "depth": np.tile([18, 17, 18], (32, 2, 1)),
        "bytes": np.array([65536, 16384, 12288]),
    }
    return raw, policy, labels


class ActionCostTest(unittest.TestCase):
    def test_rates_pair_counts_and_tail_guard(self):
        raw, policy, labels = fixture()
        raw["scores"][7, 1, 1, 1, 2] += 2**-16
        result = score.grade(raw, policy, labels)
        hits = np.array([512, 384, 256])
        batch_ms = np.array([[6, 14], [6, 18], [4, 12]])
        seconds = 64 * batch_ms / 1000
        ratio = np.array([[4 / 3, 12 / 7], [4 / 3, 12 / 7]])
        equal = np.testing.assert_array_equal
        close = np.testing.assert_allclose
        equal(result["hits"], hits)
        equal(result["both"], [256, 192, 0])
        close(result["maxError"], [0.0, 2**-16, 0.0])
        for name in ("p50", "p95"):
            close(result[name], batch_ms)
        close(result["seconds"], seconds)
        close(result["correctPerSecond"], hits[:, None] / seconds)
        close(result["msPerCorrect"], 1000 * seconds / hits[:, None])
        close(result["ratio"], ratio)
        close(result["ci"], np.repeat(ratio[..., None], 2, axis=-1))
        # The candidate beats erasure on throughput but exceeds its p95 limit.
        equal(result["passed"], [True, False])
        checked = audit.check(raw, policy, labels, result)
        self.assertTrue(checked["reproduced"])
        equal(checked["passed"], [True, False])

    def test_policy_cluster_uncertainty(self):
        raw, policy, labels = fixture(variable=True)
        result = score.grade(raw, policy, labels)
        draws = np.random.default_rng(910705).integers(32, size=(4096, 32))
        # Both tenants and both translations inherit the same policy duration.
        slow = np.count_nonzero(draws >= 16, axis=-1)
        support = (4 / 3) * (1 + 14 * slow / 32) / 10
        ci = np.quantile(support, [0.025, 0.975])
        self.assertLess(ci[0], 1)
        np.testing.assert_allclose(result["ci"][0], np.tile(ci, (2, 1)))
        np.testing.assert_allclose(result["ratio"][0], [16 / 15, 16 / 15])
        np.testing.assert_allclose(result["p50"][1], [8, 16])
        np.testing.assert_allclose(result["p95"][1], [15, 30])
        np.testing.assert_array_equal(result["passed"], [False, True])
        self.assertTrue(audit.check(raw, policy, labels, result)["reproduced"])
        result["ci"][0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            audit.check(raw, policy, labels, result)

    def test_cpu_gain_required_even_with_wall_gain(self):
        for direct_ms, passed in ((12, True), (11, False)):
            with self.subTest(cpu_ms=direct_ms):
                raw, policy, labels = fixture()
                cpu = raw["ticks"][:, :, 1, 1]
                cpu[..., 1] = cpu[..., 0] + direct_ms * 1_000_000
                result = score.grade(raw, policy, labels)
                self.assertGreater(result["ci"][0, 1, 0], 1)
                self.assertEqual(result["passed"][0], passed)
                audit.check(raw, policy, labels, result)

    def test_speed_cannot_hide_more_than_four_lost_hits(self):
        for lost in (4, 5):
            with self.subTest(lost=lost):
                raw, policy, labels = fixture()
                internal = raw["ticks"][:, :, 0]
                internal[..., 1] = internal[..., 0] + [4_000_000, 12_000_000]
                # Start with matching errors, then miss additional reports.
                raw["scores"][:, :, 0] = raw["scores"][:, :, 1]
                policy["scores"][0, 1] = policy["scores"][0, 5]
                raw["scores"][:lost, 0, 0, 0, 1] *= -1
                policy["scores"][0, 1, 0, : 2 * lost : 2, 1] *= -1
                result = score.grade(raw, policy, labels)
                self.assertEqual(result["hits"][1] - result["hits"][0], lost)
                self.assertEqual(result["passed"][0], lost == 4)
                audit.check(raw, policy, labels, result)

    def test_action_and_duration_mismatch(self):
        raw, policy, labels = fixture()
        result = score.grade(raw, policy, labels)
        raw["scores"][1, 0, 0, 0, 3] *= -1
        with self.assertRaises(ValueError):
            score.grade(raw, policy, labels)
        with self.assertRaises(ValueError):
            audit.check(raw, policy, labels, result)
        raw["scores"][1, 0, 0, 0, 3] *= -1
        window = raw["ticks"][11, 1, 2, 1]
        window[1] = window[0]
        with self.assertRaises(ValueError):
            score.grade(raw, policy, labels)
        with self.assertRaises(ValueError):
            audit.check(raw, policy, labels, result)

    def test_timer_order_depth_and_storage(self):
        raw, policy, labels = fixture()
        result = score.grade(raw, policy, labels)
        i, t, first, second, _ = raw["order"][0]
        for key, idx, new in (
            ("ticks", (i, t, second, 0, 0), raw["ticks"][i, t, first, 0, 1] - 1),
            ("order", (0, 3), first),
            ("depth", (0, 0, 1), 18),
            ("bytes", 1, 0),
        ):
            with self.subTest(field=key):
                original = raw[key][idx]
                raw[key][idx] = new
                with self.assertRaises(ValueError):
                    audit.check(raw, policy, labels, result)
                raw[key][idx] = original
