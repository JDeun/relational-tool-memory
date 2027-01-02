"""Synthetic ridge and historical reliability replay without experiment files."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayridgegate_fit as fitting
import rtm_repair_memodayridgegate_policy as policy
import rtm_repair_memodayridgegate_score as score
import rtm_repair_memodayridgegate_verify as verify


def sample(seed):
    rng = np.random.default_rng(seed)
    p = np.arange(64)
    source = rng.integers(2, size=64)
    choice = source ^ (rng.random(64) < 0.2)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    history = np.tile([[1, 4, 4], [6, 5, 5]], (64, 1, 1))
    history[::5, 1, 2] = 6
    obs = {
        "calls": (p % 8 < 3).astype(np.int64),
        "histories": history,
        "changed": p % 2,
    }
    raw = []
    for _ in (0, 1):
        scores = rng.normal(size=(64, 7, 4, 2, 2))
        scores[:, 1:3, :, 0, 0] += 3 * (2 * reports.transpose(0, 2, 1) - 1)
        scores[1::2, 1:3, :, 0, 0] *= -1
        direct = rng.normal(size=(64, 2, 4, 2, 2))
        direct[..., 1, 0] = 8
        raw.append({"scores": scores, "directScores": direct})
    return obs, choice, truth, raw


class RidgeGateVerifyTest(unittest.TestCase):
    def setUp(self):
        self.obs, self.choice, self.truth, self.raw = sample(12)

    def archive(self):
        obs, choice, truth, live = sample(97)
        baseline = np.zeros((2, 64, 8, 2, 4), dtype=np.int64)
        learned = fitting.reliability(
            fitting.group(self.obs), self.choice == self.truth["source"]
        )
        heads = [fitting.fit_reader(raw, self.truth["truth"]) for raw in self.raw]
        learned.update({k: np.stack([h[k] for h in heads]) for k in heads[0]})
        group = fitting.group(obs)
        w = learned["weight"][group]
        values = np.stack(
            [
                policy.predict(row, choice, w, head)
                for row, head in zip(live, heads, strict=True)
            ]
        )
        lock = {
            "values": values,
            "pred": (values > 0).astype(np.int64),
            "group": group,
            "w": w,
        }
        metrics = score.summarize(lock, choice, baseline, truth)
        snapshots = {
            8853: self.obs,
            8854: {"choice": self.choice},
            8855: self.raw[0],
            8856: self.raw[1],
            8873: obs,
            8874: {"choice": choice},
            8875: live[0],
            8876: live[1],
            8877: {"pred": baseline},
            8880: learned,
            8881: lock,
            8882: metrics,
        }
        for module in (verify.notice, verify.bulletin, verify.data):
            self.enterContext(
                patch.object(module, "read", side_effect=snapshots.__getitem__)
            )
        self.enterContext(
            patch.object(verify.notice, "labels", return_value=self.truth)
        )
        self.enterContext(patch.object(verify.bulletin, "labels", return_value=truth))
        self.enterContext(
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots})
        )
        return snapshots

    def test_two_model_replay_and_perturbed_confidence_interval(self):
        snapshots = self.archive()
        meta, checked = verify.report()
        self.assertEqual(meta["run"], 8883)
        np.testing.assert_array_equal(checked["reproduced"], True)
        np.testing.assert_array_equal(checked["signDrift"], 0)
        snapshots[8882]["ci"][0, 7, 0] += 0.01
        with self.assertRaisesRegex(AssertionError, "ci"):
            verify.report()

    def test_old_fit_only_constant_column_and_language_sign(self):
        params = verify.fit(self.raw[0], self.truth["truth"])
        np.testing.assert_array_equal(params["scale"][:, 0, 2], 1.0)
        np.testing.assert_allclose(params["one"][:, 0, 2], 0, atol=1e-12)
        self.assertGreater(params["one"][0, 2, 0], 0)
        self.assertLess(params["one"][1, 2, 0], 0)
        snapshots = self.archive()
        snapshots[8880]["dual"][1, 0, 0, 6] += 0.1
        with self.assertRaisesRegex(AssertionError, "dual"):
            verify.report()

    def test_checked_precedes_conflict_and_unseen_group_is_neutral(self):
        group = verify.groups(self.obs)
        self.assertEqual(group[0], 0)
        self.assertEqual(group[20], 1)
        self.assertEqual(group[4], 2)
        self.obs["calls"].fill(1)
        old = verify.trust(self.obs, self.choice, self.truth["source"])
        np.testing.assert_array_equal(old["weight"][1:], 0.5)
        grouped = verify.groups(self.obs)
        checks = verify.calibration(
            grouped, old["weight"][grouped], self.choice == self.truth["source"]
        )
        np.testing.assert_array_equal(checks["brierByGroup"][1:], -1)
        self.assertEqual(checks["brier"][2], 0.25)

    def test_weighted_readout_routes_to_opposite_if_zero_trust(self):
        head = verify.fit(self.raw[0], self.truth["truth"])
        a = verify.infer(self.raw[0], head, self.choice, np.zeros(64))
        b = verify.infer(self.raw[0], head, 1 - self.choice, np.ones(64))
        np.testing.assert_allclose(a[:, 2], b[:, 1])
        np.testing.assert_allclose(a[:, 3], b[:, 3])

    def test_pred_must_follow_strict_sign(self):
        snapshots = self.archive()
        snapshots[8881]["pred"][1, 8, 2, 0, 0] ^= 1
        with self.assertRaisesRegex(AssertionError, "pred"):
            verify.report()

    def test_old_weight_cannot_be_refit_on_live_data(self):
        snapshots = self.archive()
        snapshots[8881]["w"][7] += 0.02
        with self.assertRaisesRegex(AssertionError, "w"):
            verify.report()
