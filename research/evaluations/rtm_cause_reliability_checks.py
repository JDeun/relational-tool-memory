"""Causality, calibration and limiting-case checks for R913–916."""

import unittest

import numpy as np
import rtm_cause_conflict as conflict
import torch

score = conflict.score
replay = score.experiment.checks


class ResponseValue(unittest.TestCase):
    def test_independent_and_perfectly_informative(self):
        law = torch.zeros(16, dtype=torch.float64)
        law[:4] = 0.25
        self.assertAlmostEqual(replay.branches(law, 1, 0.01)[1], 0)
        law[:4] = torch.tensor([0.5, 0, 0, 0.5])
        self.assertAlmostEqual(replay.branches(law, 1, 0.01)[1], 0.49**2)
        self.assertAlmostEqual(replay.branches(law, 1, 0.5)[1], 0)

    def test_reconstruct_noisy_readout(self):
        rng = np.random.default_rng(5)
        for _ in range(12):
            law = torch.tensor(rng.dirichlet(np.ones(16)))
            p, g, q, f = replay.branches(law, 2, 0.01)
            rows = np.array([[i, 0, i % 2, p, g, *q, *f] for i in range(8)])
            _, pred = score.local(rows)
            for name, error in zip(score.NAMES, score.experiment.RATES, strict=True):
                expected = replay.branches(law, 2, error)[-1]
                np.testing.assert_allclose(pred[name], expected * 4, atol=1e-12, rtol=0)

    def test_no_future_or_current_response(self):
        step = np.array([[0, 1, 16, 17, 30, 32, 59, 60]])
        first = np.zeros_like(step)
        q = np.ones((*first.shape, 2)) * [0.95, 0.05]
        reply = first.copy()
        reply[0, 0] = 1
        mask = conflict.cues(step, first, reply, q)
        np.testing.assert_array_equal(
            mask["either"], [[False, True, True, False, False, False, False, False]]
        )
        reply[0, -1] = 1
        np.testing.assert_array_equal(
            conflict.cues(step, first, reply, q)["either"], mask["either"]
        )

    def test_uniform_evidence_and_future_invariance(self):
        raw = np.zeros((2, 64, 4, 7))
        raw[..., 0] = 0.6
        raw[..., 1] = 0.4
        raw[:, :, 0, 1] = 0.2
        raw[:, :, 0, 0] = 0.8
        base, w = score.full(raw)
        np.testing.assert_allclose(w, 1 / 3)
        np.testing.assert_allclose(base["adaptive"], 1 / 3)
        raw[:, 32:, 0, 6] = 50
        other, _ = score.full(raw)
        np.testing.assert_array_equal(
            base["adaptive"][:, :32], other["adaptive"][:, :32]
        )
        np.testing.assert_allclose(other["adaptive"][:, 32:], 0.2)

    def test_time_since_last_confirmation(self):
        import rtm_cause_carryover as carry

        steps = np.array([[2, 4], [0, 6]])
        np.testing.assert_array_equal(
            carry.ages(steps, 7), [[-1, -1, 0, 1, 0, 1, 2], [0, 1, 2, 3, 4, 5, 0]]
        )

    def test_binary_endpoint_certificate(self):
        import rtm_cause_carryover as carry

        p = np.array([0.2, 0.8, 0.5, 0.1])
        q = np.array([0.5, 0.4, 0.5, 0.8])
        y = np.array([1, 1, 0, 0])
        best = carry.ceiling(p, q, y)
        for alpha in np.linspace(0, 1, 101):
            gain = (p - y) ** 2 - (p + alpha * (q - p) - y) ** 2
            self.assertTrue((best >= gain - 1e-14).all())

    def test_overlapping_withdrawals_keep_equal_environment_weight(self):
        import rtm_cause_withdraw_score as withdraw

        gain = np.array([[[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]])
        valid = np.array(
            [[[True, True], [True, True]], [[True, False], [False, False]]]
        )
        means, counts = withdraw.estimate(gain, valid)
        np.testing.assert_array_equal(counts, [4, 1])
        self.assertAlmostEqual(float(means.mean()), 0.5)
        self.assertNotEqual(float(means.mean()), float(gain[valid].mean()))

    def test_censor_at_end_without_zero_padding_bias(self):
        import rtm_cause_withdraw_score as withdraw

        step = np.tile(np.arange(56, 64), (384, 1))
        early = np.ones((384, 8))
        base = np.zeros((384, 64))
        paths = [[[1.0] * n for n in range(8, 0, -1)] for _ in range(384)]
        gain, valid = withdraw.differences(paths, step, early, base, base)
        self.assertEqual(valid.sum(), 384 * 36)
        means, counts = withdraw.estimate(gain[..., 1:5], valid[..., 1:5])
        np.testing.assert_array_equal(counts, np.full((3, 128), 22))
        self.assertTrue((means == 1).all())

    def test_suspended_evidence_expires_per_reply(self):
        import rtm_cause_hold as hold

        history = {2: True, 4: False, 6: True, 8: False}
        self.assertEqual(
            hold.suspended(6, history), {"conflict": (2,), "agree": (4,), "all": (2, 4)}
        )
        self.assertEqual(hold.suspended(7, history)["conflict"], (6,))
        self.assertEqual(hold.suspended(9, history)["all"], (6, 8))
        self.assertFalse(hold.suspended(13, history)["all"])

    def test_second_contradiction_releases_before_read(self):
        import rtm_cause_release as release

        step = np.array([1, 4, 5, 7, 9, 11, 14, 17])
        conflict = np.array([False, True, False, True, True, False, False, False])
        fixed, early = release.decisions(step, conflict)
        np.testing.assert_array_equal(fixed.nonzero()[0], [5, 6, 7, 8])
        np.testing.assert_array_equal(early.nonzero()[0], [5, 6])
        self.assertFalse(release.decisions(step, np.zeros_like(conflict)).any())
