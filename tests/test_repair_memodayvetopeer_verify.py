"""Synthetic R9006 replay, including the high-reliability loss boundary."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayvetopeer_policy as policy
import rtm_repair_memodayvetopeer_score as score
import rtm_repair_memodayvetopeer_verify as audit
from rtm_repair_memodaypriority_verify import _posterior

eq = np.testing.assert_array_equal


def fixture():
    source = np.zeros((3, 512, 64), dtype=np.int64)
    asked = np.tile(np.arange(64) % 8 < 3, (512, 1))
    p = np.zeros((3, 512, 7, 64))
    p[:, :, 2, [0, 1, 2, 8, 9, 10]] = 1
    p[:, :, 0] = p[:, :, 1] = p[:, :, 2]
    p[0, :, 0, 0] = 0
    p[1:, :, 0, 16] = 1
    return {"asked": asked, "prob": p}, source


def observations():
    rng = np.random.default_rng(402)
    history = np.tile([[0, 1, 0], [2, 3, 3]], (3, 512, 64, 1, 1))
    first = rng.integers(2, size=(3, 512, 64))
    history[..., 0, 2] = first
    history[..., 1, 2] -= first
    actions = np.argsort(rng.random((512, 8, 8)), axis=2)[..., :3]
    rows = np.tile([4, 5, 4], (3, 512, 8, 3, 1))
    rows[..., 2] += (np.argsort(rng.random((512, 24)), axis=1) < 6).reshape(512, 8, 3)
    return {
        "seeds": np.arange(512),
        "history": history,
        "actions": actions,
        "observed": rows,
    }


class VetoPeerAuditTest(unittest.TestCase):
    def setUp(self):
        self.lock, self.source = fixture()

    def check(self):
        expected = score.summarize(self.lock, self.source)
        return audit.check(self.lock, self.source, expected)

    def test_exact_gain_and_strict_loss_bound(self):
        result = self.check()
        eq(result["observedHits"][:, 2], 18)
        eq(result["otherHits"][:, 2], 40)
        eq(result["hits"][:, 2], 58)
        eq(result["delta"][:, 2], [-1, 1, 1])
        eq(result["ci"][:, 2], [[-1, -1], [1, 1], [1, 1]])
        eq(result["harm"][:, 0], [False, True, True])
        eq(result["harm"][:, 2], False)
        self.assertTrue(result["passed"])
        self.assertFalse(result["adopt"])
        self.lock["prob"][0, 0, 0, 0] = 1
        self.assertTrue(self.check()["adopt"])
        self.lock["prob"][2, 0, 0, 16] = 0
        self.assertFalse(self.check()["passed"])

    def test_unasked_tie_and_change_veto(self):
        self.lock["prob"][0, 0, 2, 3] = 0.5 + 1e-12
        self.assertTrue(self.check()["passed"])
        self.lock["prob"][0, 0, 2, 3] += 1e-12
        self.assertFalse(self.check()["passed"])

    def test_exact_probe_count_is_required_in_every_world(self):
        result = self.check()
        self.lock["prob"][2, 0, 2, 0] = 0
        self.lock["prob"][2, 1, 2, 16] = 1
        with self.assertRaisesRegex(AssertionError, "observed hits"):
            audit.check(self.lock, self.source, result)

    def test_mixture_weights_update_after_evidence(self):
        votes = np.tile([True, False], (1, 8, 1))
        actions = np.array([[1, 2, 6]])
        replies = np.array([[True, True, True]])
        conditional = [_posterior(votes, actions, replies, r) for r in (0.9, 0.7, 0.5)]
        mix = audit._mixture(votes, actions, replies)
        self.assertGreater(abs(mix[0, 0] - np.mean(conditional, axis=0)[0, 0]), 1e-5)
        complement = audit._mixture(~votes, actions, ~replies)
        np.testing.assert_allclose(complement, 1 - mix, atol=1e-13)

    def test_mocked_report_with_all_analytic_groups(self):
        obs = observations()
        lock = policy.decide(obs, np.array([1.0, 0.7]))
        result = score.summarize(lock, self.source)
        panels = {9003: obs, 9004: lock, 9005: result}
        with (
            patch.object(audit.data, "read", side_effect=panels.__getitem__),
            patch.object(audit.data, "PINS", {k: str(k) for k in panels}),
            patch.object(audit.data, "labels", return_value=self.source) as labels,
        ):
            meta, out = audit.report()
            labels.assert_called_once_with(obs["seeds"])
            self.assertEqual(meta["run"], 9006)
            self.assertEqual(meta["sources"], list(map(str, panels)))
            eq(out["reproduced"], True)
            eq(out["adopt"], result["adopt"])
            labels.reset_mock()
            lock["prob"][2, -1, 4, -1] += 1e-4
            with self.assertRaisesRegex(AssertionError, "mixture"):
                audit.report()
            lock["asked"][0, 2] ^= True
            with self.assertRaisesRegex(AssertionError, "asked"):
                audit.report()
            labels.assert_not_called()

    def test_corrupt_gates_or_scores(self):
        result = self.check()
        for key, value in result.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(self.lock, self.source, result | {key: bad})
