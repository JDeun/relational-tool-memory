"""Check the frozen delivery policy on synthetic text features and histories."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycontext_policy as policy


def _primal(x, signs):
    x = x.astype(float)
    x = x - x[:128].mean(axis=0)
    x = x / np.sqrt((x * x).sum(axis=1))[:, None]
    return np.stack(
        [
            x[128:]
            @ np.linalg.solve(
                x[:128].T @ x[:128] + np.eye(x.shape[1]) * penalty, x[:128].T @ signs
            )
            for penalty in (0.01, 1)
        ]
    )


class ContextPolicyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(563)
        self.signs = rng.choice([-1, 1], size=128)
        train = (np.arange(32)[:, None] + [0, 2]) % 8
        self.test = (np.arange(32)[:, None] + [5, 1]) % 8
        self.orders = {
            "train": train,
            "test": self.test,
            "trainY": train[:, (self.signs < 0).astype(int)].T.copy(),
        }
        self.raw = {
            "h": rng.standard_normal((384, 9), dtype=np.float32),
            "final": rng.standard_normal((384, 9), dtype=np.float32),
            "gate": rng.integers(-1, 2, size=(3, 4, 256)).astype(np.float32),
            "logits": np.broadcast_to(
                np.eye(8, dtype=np.float32)[np.arange(7)][None, :, None, None, :],
                (3, 7, 256, 32, 8),
            ),
        }

    def test_report_uses_training_outcomes_and_exact_reader_order(self):
        other = dict(
            self.raw, gate=-self.raw["gate"], h=self.raw["final"], final=self.raw["h"]
        )
        bank = {8519: self.orders, 8520: self.raw, 8521: other}
        with (
            patch.object(policy.data, "read", side_effect=bank.__getitem__),
            patch.object(policy.data, "PINS", {k: str(k) for k in bank}),
        ):
            meta, z = policy.report()
        self.assertEqual(meta["run"], 8522)
        self.assertEqual(meta["sources"], ["8519", "8520", "8521"])
        np.testing.assert_array_equal(z["signs"], self.signs)
        self.assertEqual(z["prediction"].shape, (2, 3, 13, 256, 32))
        self.assertEqual(z["prediction"].dtype, np.int64)
        self.assertEqual(z["ridge"].shape, (2, 4, 256))
        self.assertEqual(z["ridge"].dtype, np.float64)
        for j, raw in enumerate((self.raw, other)):
            pred = z["prediction"][j]
            for i, k in enumerate((0, 1, 2, 9, 10, 11, 12)):
                self.assertTrue((pred[:, k] == i).all())
            for arm, k in ((3, 3), (4, 0)):
                expected = self.test[:, (raw["gate"][:, k] < 0).astype(int)].transpose(
                    1, 2, 0
                )
                np.testing.assert_array_equal(pred[:, arm], expected)
            expected = np.concatenate(
                [_primal(raw[key], self.signs) for key in ("h", "final")]
            )
            np.testing.assert_allclose(z["ridge"][j], expected, rtol=0, atol=1e-11)
            self.assertTrue(
                (
                    pred[:, 5:9]
                    == np.where(
                        expected[..., None] >= 0, self.test[:, 0], self.test[:, 1]
                    )
                ).all()
            )

    def test_test_rows_do_not_enter_training_mean(self):
        x = self.raw["h"].copy()
        before = policy._ridge(x, self.signs)
        x[-1] += 1000
        after = policy._ridge(x, self.signs)
        np.testing.assert_allclose(before[:, :-1], after[:, :-1], atol=1e-12, rtol=0)
        self.assertFalse(np.allclose(before[:, -1], after[:, -1]))

    def test_zero_ridge_and_gate_ties_keep_the_exception(self):
        x = np.zeros((384, 2), np.float32)
        x[:128, 0] = np.tile([-1, 1], 64)
        x[128:, 1] = 1
        raw = dict(self.raw, h=x, final=x, gate=np.zeros_like(self.raw["gate"]))
        pred, margins = policy._model(raw, self.test, self.signs)
        self.assertTrue((margins == 0).all())
        self.assertTrue((pred[:, 3:9] == self.test[:, 0]).all())

    def test_reject_inconsistent_labels_and_invalid_features(self):
        train, y = self.orders["train"], self.orders["trainY"]
        y[1, 4] = train[4, int(self.signs[1] > 0)]
        with self.assertRaises(ValueError):
            policy._signs(train, y)
        with self.assertRaises(ValueError):
            policy._days(np.zeros_like(train), train.shape)
        for key, bad in (
            ("gate", self.raw["gate"][:2]),
            ("logits", self.raw["logits"][..., :7]),
            ("h", np.zeros_like(self.raw["h"])),
            ("final", np.full_like(self.raw["final"], np.nan)),
        ):
            with self.assertRaises(ValueError):
                policy._model({**self.raw, key: bad}, self.test, self.signs)
