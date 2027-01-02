import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_distill as m
import rtm_carry_online_budget_confirmation_source_policy as policy
import torch


def synthetic():
    rng = np.random.default_rng(3987)
    shape = (3, 96, 32)
    lengths = rng.choice([8, 12, 24], size=shape)
    timing = rng.integers(3, size=shape)
    current = rng.integers(2, size=shape)
    high = current[..., None] ^ (np.arange(3) < timing[..., None])
    counts = rng.binomial(lengths[..., None], 0.21 + high * 0.31)
    return {
        "train_m": lengths,
        "train_counts": counts,
        "train_timing": timing,
        "train_current": current,
    }


class Distillation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_training_only_and_r5631_estimator(self):
        data = synthetic()
        for i in range(3):
            q, p = m.targets(i, data)
            ref, _ = policy.controls(dict(data, grid=np.zeros((1, 3), int)), i)
            np.testing.assert_array_equal(q, ref)
            self.assertEqual(p.shape, (96, 32, 4))
            np.testing.assert_allclose(p[..., 1:].sum(-1), 1, rtol=0, atol=1e-14)
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            masked = {k: v.copy() for k, v in data.items()}
            for x in masked.values():
                x[np.arange(3) != i] = -1
            q2, p2 = m.targets(i, dict(masked, grid=None, joint=None, q=np.nan))
            np.testing.assert_array_equal(q, q2)
            np.testing.assert_array_equal(p, p2)

    def test_direct_enumeration_with_varying_lengths(self):
        data = synthetic()
        q, prediction = m.targets(1, data)
        for length in (8, 12, 24):
            j, k = np.argwhere(data["train_m"][1] == length)[0]
            row = data["train_counts"][1, j, k]
            weights = np.empty((3, 2))
            for timing in range(3):
                for current in (0, 1):
                    weight = [0.5, 0.25, 0.25][timing] / 2
                    for step, t in enumerate(row):
                        rate = q[1 - current if step < timing else current]
                        weight *= rate**t * (1 - rate) ** (length - t)
                    weights[timing, current] = weight
            weights /= weights.sum()
            np.testing.assert_allclose(
                prediction[j, k],
                [weights[:, 1].sum(), *weights.sum(1)],
                atol=1e-14,
                rtol=0,
            )

    def test_uninformative_counts_and_rejected_holdout(self):
        data = synthetic()
        data["train_counts"] = np.repeat(data["train_m"][..., None] // 2, 3, -1)
        q, p = m.targets(0, data)
        np.testing.assert_array_equal(q, [0.5, 0.5])
        np.testing.assert_allclose(p, np.broadcast_to([0.5, 0.5, 0.25, 0.25], p.shape))
        data["train_m"][0, 0, 0] = 16
        with self.assertRaises(ValueError):
            m.targets(0, data)

    def test_one_hot_targets_replay_hard_label_training(self):
        data = synthetic()
        current = data["train_current"][2, ..., None]
        timing = np.eye(3)[data["train_timing"][2]]
        target = np.concatenate((current, timing), axis=-1)
        baseline, loss = m.recurrent.fit(None, "direct", 2, data)
        with patch.object(m, "targets", return_value=(None, target)):
            params, history = m.fit(None, "direct", 2, data)
        np.testing.assert_allclose(history, loss, rtol=1e-11, atol=1e-12)
        for value, expected in zip(params, baseline, strict=True):
            torch.testing.assert_close(value, expected, rtol=1e-11, atol=1e-12)

    def test_soft_label_training_keeps_real_recurrent_path(self):
        class Reader:
            calls = 0

            def features(self, z, kind):
                self.calls += 1
                return z.flatten(1).tanh()

        reader = Reader()
        data = synthetic()
        p, history = m.fit(reader, "hidden", 0, data)
        self.assertEqual(reader.calls, 96 * 3)
        self.assertEqual(history.shape, (96, 3))
        self.assertTrue(np.isfinite(history).all())
        self.assertTrue(all(not x.requires_grad for x in p))
        self.assertFalse(torch.equal(p[0], m.recurrent.init(0)[0]))


if __name__ == "__main__":
    unittest.main()
