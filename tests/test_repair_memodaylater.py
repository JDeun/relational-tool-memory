"""R9192–98. Check delayed source binding and its adoption gates without a model."""

import unittest

import numpy as np
import rtm_repair_memodaylater_data as d
import rtm_repair_memodaylater_verify as audit
from rtm_repair_memodaylater_fit import fit
from rtm_repair_memodaylater_score import grade

eq = np.testing.assert_array_equal


class LaterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = d.read(9192)
        cls.signs = audit._join(cls.bank)
        cls.labels = d.labels()

    def test_bank(self):
        meta, replay = d.report()
        self.assertEqual(meta["registration"], d.REG)
        self.assertEqual(replay.keys(), self.bank.keys())
        for key in replay:
            eq(replay[key], self.bank[key])
        eq(audit._labels(self.bank), self.labels)
        for key in ("train_reports", "reports"):
            a, b = self.bank[key].transpose(2, 0, 1)
            eq(np.sort(a), np.sort(b))
            self.assertFalse((a == b).any())
        for y in (self.labels, self.bank["labels"]):
            eq(np.sort(y @ [2, 1]), np.tile(np.arange(4), (64, 1)))
        eq(self.signs[..., ::2], self.signs[..., 1::2])
        changed = self.signs[0, 0, ::2] != self.signs[1, 0, ::2]
        eq(changed.reshape(2, 16).sum(1), [8, 8])
        with self.assertRaises(ValueError):
            d.pair(np.ones((64, 4)), 919202)

    def test_shared_and_source_specific_weights(self):
        rng = np.random.default_rng(9194)
        raw = {
            name: rng.normal(size=(64, 4, 8)).astype(np.float32)
            for name in ("a", "b", "z17", "z18", "z20")
        }
        for name in ("h18", "h20"):
            raw[name] = rng.normal(size=(2, 64, 4, 8)).astype(np.float32)
        y = self.bank["labels"]
        heads = fit(raw, y)
        audit._heads(heads, raw, y)
        for name in ("internal20_w", "jointB_w"):
            altered = heads[name].copy()
            altered[1, 0] += 0.01
            with self.assertRaises(ValueError):
                audit._heads(heads | {name: altered}, raw, y)

    def test_marker_precedes_question_end(self):
        z = np.zeros((64, 4, 1024), np.float32)
        panel = dict.fromkeys(("a", "b", "z17", "z18", "z20"), z)
        h = np.broadcast_to(z, (2, *z.shape))
        panel.update(
            h18=h,
            h20=h,
            direction=self.signs,
            seconds=np.ones(32),
            positions=np.tile(np.arange(4), (64, 4, 1)),
            errors=np.zeros((32, 2, 3)),
            check=np.zeros((2, 3)),
        )
        self.assertTrue(audit._capture(panel, self.signs))
        panel["positions"][0, 0, 2] = 3
        with self.assertRaises(ValueError):
            audit._capture(panel, self.signs)

    def synthetic(self):
        # Internal answers perfectly follow the stored source, even when wrong.
        # All controls always read A, including for the tenant whose rule says B.
        a, b = (2.0 * self.labels - 1).transpose(2, 0, 1)
        scores = np.broadcast_to(a, (3, len(d.ARMS), 2, 64, 4)).copy()
        scores[:, 0] = np.where(self.signs[..., None] > 0, a, b)
        split = np.stack((a, b, a), -1)[[0, 1, 32, 33], 0]
        policy = {
            "direction": self.signs,
            "scores": scores,
            "pred": (scores > 0).astype(np.int8),
            "splitScores": split,
        }
        raw = {
            "errors": np.zeros((32, 2, 3)),
            "check": np.zeros((2, 3)),
            "cache": np.tile([0.0, 1.0, 1.0, 1.0, 0.0, 0.0], (4, 1)),
            "general": np.zeros((24, 3)),
        }
        return policy, raw

    def test_clean_truth_during_corruption(self):
        policy, raw = self.synthetic()
        s = grade(policy, self.labels, raw)
        eq(s["hits"][:, 0], [512, 384, 512])
        eq(s["both"][:, 0], [128, 64, 128])
        eq(s["different"][:, 0], [128, 128, 128])
        eq(s["agree"][:, 0], [256, 256, 256])
        eq(s["ci"][1], [128, 128])
        self.assertTrue(s["unique"])
        for key in ("scores", "pred"):
            policy[key][:, -1] = policy[key][:, 0]
        s = grade(policy, self.labels, raw)
        self.assertTrue(s["useful"])
        self.assertFalse(s["unique"])

    def test_agreement_loss_limit(self):
        # Change equally across phases and tenants, outside the split probes.
        match = np.argwhere(self.labels[..., 0] == self.labels[..., 1])
        for pairs in (2, 3):
            policy, raw = self.synthetic()
            rows, cols = match[-pairs:].T
            policy["scores"][:, 0, :, rows, cols] *= -1
            policy["pred"][:, 0, :, rows, cols] ^= 1
            s = grade(policy, self.labels, raw)
            self.assertTrue(s["stable"])
            self.assertEqual(s["agree"][0, 0], 256 - 2 * pairs)
            self.assertEqual(s["useful"], pairs == 2)

    def test_diagnostics_override_perfect_accuracy(self):
        for key, index, value in (
            ("errors", (4, 1, 2), 1.1e-4),
            ("check", (1, 2), 1.1e-4),
            ("cache", (0, 0), 1e-8),
            ("cache", (2, 3), 0.0),
            ("cache", (0, 4), 1.1e-4),
            ("cache", (1, 5), 1.1e-4),
            ("general", (0, 2), 1.0),
            ("splitScores", (2, 1), None),
            ("scores", (2, 0, 1, 5, 2), None),
        ):
            with self.subTest(key=key, index=index):
                policy, raw = self.synthetic()
                values = policy[key] if key in policy else raw[key]
                if key == "splitScores":
                    values[index] *= -1
                elif key == "scores":
                    values[index] *= 2  # Same binary answer, different restored score.
                else:
                    values[index] = value
                s = grade(policy, self.labels, raw)
                self.assertEqual(s["hits"][0, 0], 512)
                for gate in ("stable", "useful", "unique"):
                    self.assertFalse(s[gate])
