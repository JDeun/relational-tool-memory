"""R9223–29. Distinguish the internal write from a supplied report and score recovery."""

import unittest

import numpy as np
import rtm_repair_memodaygate_data as d
import rtm_repair_memodaygate_verify as audit
from rtm_repair_memodaygate_policy import combine
from rtm_repair_memodaygate_score import grade

eq = np.testing.assert_array_equal


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = d.read(9223)
        cls.signs = audit._join(cls.bank)
        cls.order, cls.labels = d.pairing()

    def test_fresh_panel_and_pairing(self):
        meta, data = d.report()
        self.assertEqual(meta["registration"], d.REG)
        self.assertEqual(data.keys(), self.bank.keys())
        for key in data:
            eq(data[key], self.bank[key])
        eq(audit._labels({}, {}, self.bank), self.labels)
        seen = {"used": self.bank["reports"][:1]}
        for previous in ((seen, {}), ({}, seen)):
            with self.assertRaises(ValueError):
                audit._labels(*previous, self.bank)
        eq(np.sort(self.labels @ [2, 1]), np.tile(np.arange(4), (64, 1)))
        for col in self.order.transpose(2, 0, 1):
            eq(np.sort(col), np.tile(np.arange(4), (64, 1)))
        self.assertFalse(np.any(self.order[..., 0] == self.order[..., 1]))

    def test_evidence_integrity(self):
        eq(self.signs[0], self.signs[2])
        eq(self.signs[:, 0], -self.signs[:, 1])
        eq(self.signs[..., ::2], self.signs[..., 1::2])
        changes = self.signs[0, 0, ::2] != self.signs[1, 0, ::2]
        eq(changes.reshape(2, 16).sum(1), [8, 8])
        right = self.bank["right"].copy()
        right[2, 1, 14, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            audit._join(self.bank | {"right": right})

    def test_off_and_reverse_keep_external_report(self):
        # The internal state contributes ten times the selected sign. The
        # unchanged report contributes the sign itself in both interventions.
        a = np.ones((64, 4, 1))
        h = np.stack((10 * a, -10 * a))
        raw = {
            "a": a,
            "b": -a,
            "x": 3 * a,
            "z17": 2 * a,
            "h": h,
            "swap": -h,
            "add": h,
            "direction": self.signs,
        }
        heads = {}
        for key in ("gate", "concat", "post", "swap", "alone", "add", "pooled"):
            width = 1 if key in ("alone", "add", "pooled") else 2
            heads[key + "_loc"] = np.zeros((2, width))
            heads[key + "_sd"] = np.ones((2, width))
            heads[key + "_w"] = np.ones((2, width))
            heads[key + "_bias"] = np.zeros(2)
        policy = combine(self.bank, heads, raw)
        signs = np.repeat(self.signs[..., None], 4, axis=-1)
        gate, off, reverse, erased = policy["scores"][:, :4].swapaxes(0, 1)
        eq(gate, 11 * signs)
        eq(off, 2 + signs)
        eq(reverse, -9 * signs)
        eq(erased, np.full_like(signs, 2))
        audit._decisions(raw, self.signs, heads, policy)
        # Reversing both paths would produce the wrong matched control.
        policy["scores"][:, 2] = -gate
        with self.assertRaises(AssertionError):
            audit._decisions(raw, self.signs, heads, policy)

    def synthetic(self):
        a, b = (2.0 * self.labels - 1).transpose(2, 0, 1)
        scores = np.broadcast_to(a, (3, len(d.ARMS), 2, 64, 4)).copy()
        scores[:, 0] = np.where(self.signs[..., None] > 0, a, b)
        policy = {
            "direction": self.signs,
            "scores": scores,
            "pred": (scores > 0).astype(np.int8),
        }
        train = {"errors": np.zeros((32, 3))}
        raw = {
            "errors": np.zeros((32, 3)),
            "check": np.zeros((2, 2)),
            "general": np.zeros((24, 3)),
        }
        return policy, train, raw

    def test_clean_truth_during_corruption_and_recovery(self):
        policy, train, raw = self.synthetic()
        score = grade(policy, self.labels, train, raw)
        eq(score["hits"][:, 0], [512, 384, 512])
        eq(score["both"][:, 0], [128, 64, 128])
        eq(score["different"][:, 0], [128, 128, 128])
        eq(score["agree"][:, 0], [256, 256, 256])
        eq(score["conflict"][:, 0], [256, 128, 256])
        eq(score["ci"][3], [128, 128])
        for flag in ("stable", "useful", "causal", "candidate"):
            self.assertTrue(score[flag])

    def test_isolated_control_ties_invalidate_different_flags(self):
        for arm, name in enumerate(d.ARMS[1:], start=1):
            with self.subTest(arm=name):
                policy, train, raw = self.synthetic()
                for key in ("scores", "pred"):
                    policy[key][:, arm] = policy[key][:, 0]
                score = grade(policy, self.labels, train, raw)
                self.assertTrue(score["stable"])
                self.assertEqual(score["useful"], name != "erased")
                self.assertEqual(score["causal"], name not in ("off", "reverse"))
                self.assertFalse(score["candidate"])

    def test_joint_correct_floor_and_agreement_budget(self):
        mask = self.labels[..., 0] != self.labels[..., 1]
        for remaining in (79, 80):
            policy, train, raw = self.synthetic()
            rows, cols = np.argwhere(mask)[remaining:].T
            for values in (policy["scores"], policy["pred"]):
                values[:, 0, 1, rows, cols] = values[:, 0, 0, rows, cols]
            score = grade(policy, self.labels, train, raw)
            self.assertEqual(score["both"][0, 0], remaining)
            self.assertTrue(score["causal"])
            self.assertEqual(score["useful"], remaining == 80)
            self.assertEqual(score["candidate"], remaining == 80)
        for count in (2, 3):
            policy, train, raw = self.synthetic()
            rows, cols = np.argwhere(~mask)[:count].T
            policy["scores"][:, 0, :, rows, cols] *= -1
            policy["pred"][:, 0, :, rows, cols] ^= 1
            score = grade(policy, self.labels, train, raw)
            self.assertEqual(score["agree"][0, 0], 256 - 2 * count)
            self.assertTrue(score["causal"])
            self.assertEqual(score["useful"], count == 2)
            self.assertEqual(score["candidate"], count == 2)

    def test_diagnostics_and_exact_score_restoration(self):
        for panel, key, index in (
            ("train", "errors", (0, 0)),
            ("raw", "errors", (31, 2)),
            ("raw", "check", (0, 0)),
            ("raw", "check", (1, 1)),
            ("raw", "general", (0, 0)),
            ("raw", "general", (23, 2)),
            ("policy", "scores", (2, 0, 1, 5, 2)),
        ):
            with self.subTest(panel=panel, key=key, index=index):
                policy, train, raw = self.synthetic()
                if panel == "policy":
                    # Preserve the decision and change the restored score.
                    policy[key][index] *= 1.01
                else:
                    (train if panel == "train" else raw)[key][index] = 1.1e-4
                score = grade(policy, self.labels, train, raw)
                self.assertEqual(score["hits"][0, 0], 512)
                for flag in ("stable", "useful", "causal", "candidate"):
                    self.assertFalse(score[flag])
