"""Synthetic priority checks. No experiment arrays or labels are loaded."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypriority_policy as policy
import rtm_repair_memodaypriority_score as score
import rtm_repair_memodaypriority_verify as audit

eq = np.testing.assert_array_equal


def observations():
    rng = np.random.default_rng(73)
    first = rng.integers(2, size=(3, 256, 64))
    history = np.tile([[0, 1, 0], [2, 3, 3]], (3, 256, 64, 1, 1))
    history[..., 0, 2] = first
    history[..., 1, 2] -= first
    actions = np.argsort(rng.random((256, 8, 8)), axis=-1)[..., :3]
    observed = np.tile([4, 5, 4], (3, 256, 8, 3, 1))
    observed[..., 2] += rng.integers(2, size=(256, 8, 3))
    return {
        "seeds": np.arange(256),
        "history": history,
        "actions": actions,
        "observed": observed,
        "train_seeds": np.arange(300, 500),
        "train_source": rng.integers(2, size=(200, 64)),
    }


def gates():
    source = np.zeros((3, 256, 64), dtype=np.int64)
    p = np.zeros((3, 256, 5, 64))
    p[:, :, [0, 2, 3, 4], 0] = 1
    # One error in 64 ties a constant 1/8 forecast in squared loss.
    p[1, :, 1] = 0.125
    p[2, :, 1] = 0.25
    p[2, 0, 2, 0] = 0
    progress = np.full((4, 3, 256, 64), 0.5)
    progress[1, :, :, :2] += 2e-12
    progress[2, :, :, :1] += 0.5e-12
    progress[-1] = p[:, :, 1]
    counter = progress[-1].copy()
    counter[:, :, 0] = 0.5 + 1e-12
    counter[:, :, 1] = 0.5 + 2e-12
    return {"prob": p, "progress": progress, "counter": counter}, source


class PriorityAuditTest(unittest.TestCase):
    def test_all_marginals_and_fair_position_case(self):
        obs = observations()
        args = obs["history"], obs["actions"], obs["observed"]
        p = policy.decide(obs, np.array([1.2, 0.3]))["prob"]
        audit._references(*args, p)
        # With reliability 1/2 only directly queried addresses are informative.
        expected = np.full((256, 8, 8), 0.5)
        selected_b = obs["observed"][2, ..., 2] == 5
        np.put_along_axis(
            expected, obs["actions"], np.where(selected_b, 0.75, 0.25), axis=-1
        )
        np.testing.assert_allclose(
            p[2, :, 4], expected.reshape(256, 64), atol=1e-12, rtol=0
        )
        for arm in (3, 4):
            bad = p.copy()
            bad[2, -1, arm, -1] += 0.001
            with self.assertRaisesRegex(AssertionError, f"Direct arm {arm}"):
                audit._references(*args, bad)

    def test_invalid_probe_or_history(self):
        obs = observations()
        args = obs["history"], obs["actions"], obs["observed"]
        actions = obs["actions"]
        actions[0, 0, :2] = actions[0, 0, :2][0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit._references(*args, None)
        obs["history"][0, 0, 0, :, 2] = [0, 2]
        with self.assertRaisesRegex(ValueError, "conflict"):
            audit._references(*args, None)

    def test_exact_thresholds_ties_and_calibration(self):
        lock, source = gates()
        result = audit.check(lock, source, score.summarize(lock, source))
        eq(result["delta"][0], [1, 0, 1, 1, 1])
        eq(result["delta"][2, 2], 255 / 256)
        eq(result["progressHits"][:, 0], [64, 62, 64, 64])
        eq(result["changed"], 256)
        eq(result["passed"], [True, True, False])
        eq(result["strong"], [True, False, False])
        eq(result["harm"], [False, False, True])

    def test_paired_world_lower_bound_veto(self):
        lock, source = gates()
        p = lock["prob"]
        p[0, :, 0] = 0
        p[0, :5, 0] = 1
        p[0, 5, 1] = 1
        p[0, 5, 2] = 1
        result = audit.check(lock, source, score.summarize(lock, source))
        eq(result["delta"][0, 0], 1)
        self.assertLessEqual(result["ci"][0, 0, 0], 0)
        self.assertFalse(result["passed"][0])

    def test_reject_tampering(self):
        lock, source = gates()
        expected = score.summarize(lock, source)
        for key, value in expected.items():
            with self.subTest(key=key):
                invalid = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(lock, source, expected | {key: invalid})
        lock["counter"][0, 1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "counter"):
            audit.check(lock, source, expected)

    def test_report_checks_controls_before_opening_labels(self):
        obs = observations()
        source = np.random.default_rng(22).integers(2, size=(3, 256, 64))
        lock = policy.decide(obs, np.array([1.25, 0.6]))
        result = score.summarize(lock, source)
        panels = {8998: obs, 9000: lock, 9001: result}
        with (
            patch.object(audit.data, "read", side_effect=panels.__getitem__),
            patch.object(audit.data, "labels", return_value=source) as labels,
            patch.object(audit.data, "PINS", {k: str(k) for k in panels}),
        ):
            meta, out = audit.report()
            self.assertEqual(meta["run"], 9002)
            self.assertEqual(meta["sources"], list(map(str, panels)))
            labels.assert_called_once_with(obs["seeds"])
            eq(out["reproduced"], True)
            for key in ("passed", "strong", "harm"):
                eq(out[key], result[key])
            labels.reset_mock()
            obs["source"] = source
            with self.assertRaisesRegex(ValueError, "held-out"):
                audit.report()
            del obs["source"]
            obs["train_seeds"][0] = 0
            with self.assertRaisesRegex(ValueError, "overlap"):
                audit.report()
            obs["train_seeds"][0] = 300
            lock["prob"][0, 0, 4, 0] += 0.01
            with self.assertRaisesRegex(AssertionError, "Direct arm"):
                audit.report()
            labels.assert_not_called()
