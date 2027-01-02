"""R9206–12. Check paired source spans and the adoption gates without a model."""

import unittest

import numpy as np
import rtm_repair_memodayspan_data as d
import rtm_repair_memodayspan_verify as audit
from rtm_repair_memodayspan_score import grade

eq = np.testing.assert_array_equal


class SpanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = d.read(9206)
        cls.signs = audit._join(cls.bank)
        cls.order, cls.labels = d.pairing()

    def test_panel(self):
        meta, replay = d.report()
        self.assertEqual(meta["registration"], d.REG)
        self.assertEqual(replay.keys(), self.bank.keys())
        for name in replay:
            eq(replay[name], self.bank[name])
        eq(audit._labels({}, self.bank), self.labels)
        with self.assertRaises(ValueError):
            audit._labels({"seen": self.bank["questions"][:1]}, self.bank)
        eq(np.sort(self.labels @ [2, 1]), np.tile(np.arange(4), (64, 1)))
        a, b = self.order.transpose(2, 0, 1)
        for source in (a, b):
            eq(np.sort(source), np.tile(np.arange(4), (64, 1)))
        self.assertFalse((a == b).any())

    def test_evidence_changes_only_the_intended_policies(self):
        eq(self.signs[0], self.signs[2])
        eq(self.signs[:, 0], -self.signs[:, 1])
        eq(self.signs[..., ::2], self.signs[..., 1::2])
        changed = self.signs[0, 0, ::2] != self.signs[1, 0, ::2]
        eq(changed.reshape(2, 16).sum(1), [8, 8])
        tampered = self.bank["right"].copy()
        tampered[2, 0, 0, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            audit._join(self.bank | {"right": tampered})

    def test_nonoverlapping_span_positions(self):
        z = np.zeros((64, 4, 1024), np.float32)
        panel = dict.fromkeys(("a", "b", "x", "z16", "z17"), z)
        panel.update(
            h=np.broadcast_to(z, (2, *z.shape)),
            direction=self.signs,
            positions=np.tile([2, 6, 9], (64, 4, 1)),
            seconds=np.ones(32),
            errors=np.zeros(32),
            check=np.zeros((2, 2)),
        )
        self.assertTrue(audit._capture(panel, self.signs))
        for invalid in ([-1, 6, 9], [2, 2, 9], [2, 6, 6]):
            panel["positions"][0, 0] = invalid
            with self.assertRaises(ValueError):
                audit._capture(panel, self.signs)

    def synthetic(self):
        # The internal path always follows the stored relation, even when
        # corrupted. The erased and direct controls initially always read A.
        a, b = (2.0 * self.labels - 1).transpose(2, 0, 1)
        scores = np.broadcast_to(a, (3, len(d.ARMS), 2, 64, 4)).copy()
        scores[:, 0] = np.where(self.signs[..., None] > 0, a, b)
        policy = {
            "direction": self.signs,
            "scores": scores,
            "pred": (scores > 0).astype(np.int8),
        }
        train = {"errors": np.zeros(32), "check": np.zeros((2, 2))}
        raw = {
            "errors": np.zeros(32),
            "check": np.zeros((2, 2)),
            "general": np.zeros((24, 3)),
        }
        return policy, train, raw

    def test_fixed_clean_truth_and_restore(self):
        policy, train, raw = self.synthetic()
        score = grade(policy, self.labels, train, raw)
        eq(score["hits"][:, 0], [512, 384, 512])
        eq(score["both"][:, 0], [128, 64, 128])
        eq(score["different"][:, 0], [128, 128, 128])
        eq(score["agree"][:, 0], [256, 256, 256])
        eq(score["conflict"][:, 0], [256, 128, 256])
        eq(score["ci"][1], [128, 128])
        self.assertTrue(score["unique"])

    def test_each_direct_control_can_block_uniqueness(self):
        for arm in range(2, len(d.ARMS)):
            with self.subTest(arm=d.ARMS[arm]):
                policy, train, raw = self.synthetic()
                for key in ("scores", "pred"):
                    policy[key][:, arm] = policy[key][:, 0]
                score = grade(policy, self.labels, train, raw)
                self.assertTrue(score["useful"])
                self.assertFalse(score["unique"])

    def test_agreement_loss_budget(self):
        match = np.argwhere(self.labels[..., 0] == self.labels[..., 1])
        for count in (2, 3):
            policy, train, raw = self.synthetic()
            rows, cols = match[:count].T
            policy["scores"][:, 0, :, rows, cols] *= -1
            policy["pred"][:, 0, :, rows, cols] ^= 1
            score = grade(policy, self.labels, train, raw)
            self.assertTrue(score["stable"])
            self.assertEqual(score["agree"][0, 0], 256 - 2 * count)
            self.assertEqual(score["useful"], count == 2)

    def test_joint_accuracy_floor(self):
        conflict = np.argwhere(self.labels[..., 0] != self.labels[..., 1])
        for remaining in (79, 80):
            policy, train, raw = self.synthetic()
            rows, cols = conflict[remaining:].T
            for key in ("scores", "pred"):
                values = policy[key]
                values[:, 0, 1, rows, cols] = values[:, 0, 0, rows, cols]
            score = grade(policy, self.labels, train, raw)
            self.assertEqual(score["both"][0, 0], remaining)
            self.assertEqual(score["useful"], remaining == 80)

    def test_diagnostics_override_perfect_accuracy(self):
        for origin, key, index, value in (
            ("train", "errors", 31, 1.1e-4),
            ("raw", "errors", 1, 1.1e-4),
            ("train", "check", (1, 0), 1.1e-4),
            ("raw", "check", (0, 0), 1.1e-4),
            ("train", "check", (1, 1), 1e-8),
            ("raw", "check", (0, 1), 1e-8),
            ("raw", "general", (0, 0), 1e-8),
            ("raw", "general", (23, 2), 1.0),
            ("policy", "scores", (2, 0, 1, 5, 2), 2.0),
        ):
            with self.subTest(origin=origin, key=key, index=index):
                policy, train, raw = self.synthetic()
                if origin == "policy":
                    # Same binary answer after correction but a different score.
                    policy[key][index] *= value
                else:
                    panel = raw if origin == "raw" else train
                    panel[key][index] = value
                score = grade(policy, self.labels, train, raw)
                self.assertEqual(score["hits"][0, 0], 512)
                for gate in ("stable", "useful", "unique"):
                    self.assertFalse(score[gate])
