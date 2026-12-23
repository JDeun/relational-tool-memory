"""R9237–41. Fresh inputs and synthetic no-bypass intervention checks."""

import unittest

import numpy as np
import rtm_repair_memodayonly_data as d
import rtm_repair_memodayonly_verify as audit
from rtm_repair_memodayonly_policy import combine
from rtm_repair_memodayonly_score import grade

eq = np.testing.assert_array_equal


class OnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = d.read(9237)
        cls.signs = audit._join(cls.bank)
        cls.order, cls.labels = d.pairing()

    def test_independent_panel(self):
        meta, replay = d.report()
        self.assertEqual(meta["registration"], d.REG)
        self.assertEqual(self.bank.keys(), replay.keys())
        for key in replay:
            eq(replay[key], self.bank[key])
        eq(audit._labels({}, {}, {}, self.bank), self.labels)
        for i in range(3):
            prior = [{}, {}, {}]
            prior[i]["seen"] = self.bank["reports"][:1]
            with self.assertRaises(ValueError):
                audit._labels(*prior, self.bank)
        eq(np.sort(self.labels @ [2, 1]), np.tile(np.arange(4), (64, 1)))
        for source in self.order.transpose(2, 0, 1):
            eq(np.sort(source), np.tile(np.arange(4), (64, 1)))
        self.assertFalse((self.order[..., 0] == self.order[..., 1]).any())

    def test_fresh_evidence_and_restoration(self):
        eq(self.signs[0], self.signs[2])
        eq(self.signs[:, 0], -self.signs[:, 1])
        eq(self.signs[..., ::2], self.signs[..., 1::2])
        changed = self.signs[0, 0, ::2] != self.signs[1, 0, ::2]
        eq(changed.reshape(2, 16).sum(1), [8, 8])
        for field in (0, 1):
            tampered = self.bank["right"].copy()
            tampered[2, 1, 0, 1, field] ^= 1
            with self.assertRaises(AssertionError):
                audit._join(self.bank | {"right": tampered})

    def test_off_and_reverse_have_no_report_bypass(self):
        # Unequal magnitudes distinguish swapping institutions from negating
        # the gate score. A deliberately strong report would reveal a bypass.
        unit = np.ones((64, 4, 1))
        h = np.stack((6 * unit, -4 * unit))
        raw = {
            "a": 8 * unit,
            "b": -8 * unit,
            "h": h,
            "swap": -h,
            "x": unit,
            "z17": 3 * unit,
            "add": h,
            "direction": self.signs,
        }
        heads = {}
        for arm in ("gate", "concat", "post", "swap", "alone", "add", "pooled"):
            width = 1 if arm in ("alone", "add", "pooled") else 2
            heads[arm + "_loc"] = np.zeros((2, width))
            heads[arm + "_sd"] = np.ones((2, width))
            heads[arm + "_w"] = np.ones((2, width))
            heads[arm + "_bias"] = np.zeros(2)
        policy = combine(self.bank, heads, raw)
        s = np.repeat(self.signs[..., None], 4, axis=-1)
        scores = policy["scores"]
        eq(scores[:, 0], 1 + 5 * s)
        eq(scores[:, 1], np.full_like(s, 3))
        eq(scores[:, 2], 1 - 5 * s)
        eq(scores[:, 5], 1 + 13 * s)
        audit._decisions(raw, self.signs, heads, policy)
        for index in (0, 1, 2):
            bad = scores.copy()
            bad[:, index] += 8 * s
            with self.assertRaises(AssertionError):
                audit._decisions(raw, self.signs, heads, policy | {"scores": bad})

    def synthetic(self):
        a, b = (2.0 * self.labels - 1).transpose(2, 0, 1)
        scores = np.broadcast_to(a, (3, len(d.ARMS), 2, 64, 4)).copy()
        scores[:, 0] = np.where(self.signs[..., None] > 0, a, b)
        scores[:, 2] = scores[:, 0, ::-1]
        return scores, {
            "errors": np.zeros((32, 3)),
            "check": np.zeros((2, 2)),
            "general": np.zeros((24, 3)),
        }

    def evaluate(self, scores, raw):
        policy = {"scores": scores, "pred": scores > 0, "direction": self.signs}
        return grade(policy, self.labels, raw)

    def test_clean_truth_through_corruption(self):
        result = self.evaluate(*self.synthetic())
        eq(result["hits"][:, 0], [512, 384, 512])
        eq(result["hits"][:, 1], [384, 384, 384])
        eq(result["hits"][:, 2], [256, 384, 256])
        eq(result["agree"][:, 0], result["agree"][:, 2])
        eq(result["conflict"][:, 0] + result["conflict"][:, 2], [256] * 3)
        eq(result["both"][:, 0], [128, 64, 128])
        eq(result["different"][:, 0], [128] * 3)
        eq(result["ci"][1:3], [[128, 128], [256, 256]])
        for key in ("stable", "useful", "direct", "candidate"):
            self.assertTrue(result[key])

    def test_erasing_gate_removes_usefulness(self):
        scores, raw = self.synthetic()
        scores[:, 0] = scores[:, 2] = scores[:, 1]
        # Weaker direct readers preserve the independent direct advantage.
        scores[:, 3:5] = -scores[:, 1:2]
        result = self.evaluate(scores, raw)
        self.assertTrue(result["stable"])
        self.assertFalse(result["useful"])
        self.assertTrue(result["direct"])
        self.assertFalse(result["candidate"])

    def test_only_prespecified_direct_ties_block_candidate(self):
        for index, name in enumerate(d.ARMS[3:], 3):
            with self.subTest(arm=name):
                scores, raw = self.synthetic()
                scores[:, index] = scores[:, 0]
                result = self.evaluate(scores, raw)
                self.assertTrue(result["useful"])
                for flag in ("direct", "candidate"):
                    self.assertEqual(result[flag], name not in ("concat", "post"))

    def test_direct_threshold_and_paired_interval(self):
        for losses in (7, 8):
            scores, raw = self.synthetic()
            scores[:, 3] = scores[:, 0]
            scores[:, 3, 0, : 2 * losses : 2, 0] *= -1
            result = self.evaluate(scores, raw)
            self.assertGreater(result["ci"][3, 0], 0)
            self.assertEqual(result["direct"], losses == 8)
        scores, raw = self.synthetic()
        scores[:, 3] = scores[:, 0]
        scores[:, 3, 0, :2, :] *= -1
        result = self.evaluate(scores, raw)
        self.assertEqual(result["hits"][0, 3], 504)
        self.assertEqual(result["ci"][3, 0], 0)
        self.assertFalse(result["direct"])

    def test_joint_accuracy_and_agreement_gates(self):
        mask = self.labels[..., 0] != self.labels[..., 1]
        for count in (79, 80):
            scores, raw = self.synthetic()
            rows, cols = np.argwhere(mask)[count:].T
            scores[:, 0, 1, rows, cols] = scores[:, 0, 0, rows, cols]
            scores[:, 2] = scores[:, 0, ::-1]
            result = self.evaluate(scores, raw)
            self.assertEqual(result["both"][0, 0], count)
            self.assertTrue(result["direct"])
            self.assertEqual(result["useful"], count == 80)
            self.assertEqual(result["candidate"], count == 80)
        for count in (2, 3):
            scores, raw = self.synthetic()
            rows, cols = np.argwhere(~mask)[:count].T
            scores[:, 0, :, rows, cols] *= -1
            scores[:, 2] = scores[:, 0, ::-1]
            result = self.evaluate(scores, raw)
            self.assertEqual(result["agree"][0, 0], 256 - 2 * count)
            self.assertEqual(result["useful"], count == 2)

    def test_diagnostics_and_restored_score(self):
        for key, index in (
            ("errors", (31, 2)),
            ("check", (1, 0)),
            ("check", (0, 1)),
            ("general", (0, 0)),
            ("general", (23, 2)),
            ("scores", (2, 0, 0, 0, 0)),
        ):
            with self.subTest(key=key, index=index):
                scores, raw = self.synthetic()
                if key == "scores":
                    scores[index] *= 1.01
                else:
                    raw[key][index] = 1.1e-4
                result = self.evaluate(scores, raw)
                self.assertEqual(result["hits"][2, 0], 512)
                for flag in ("stable", "useful", "direct", "candidate"):
                    self.assertFalse(result[flag])
