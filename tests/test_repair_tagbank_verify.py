"""Synthetic role orders, neutral states and logits for R7101."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_tagbank_verify as check
from rtm_repair_tagbank_tools import bank, execute


def fixture():
    values = bank()
    history = np.array(list(np.ndindex(8, 2, 2, 2)))
    rows = []
    for g, lng, s, v in history:
        x = values[g, 2 * lng + v]
        rows.append([x, execute(g, s, x)])
    index, examples, order = [], [], []
    for g, lng, s, t in np.ndindex(8, 2, 2, 4):
        x = values[g, 4 + 8 * lng + 4 * s + t]
        index.append([g, lng, s])
        examples.append([x, execute(g, s, x)])
        order.append(np.roll([0, 2, 3, 1], t) + 8 * g + 4 * lng)
    return {
        "historyIndex": history,
        "historyExample": np.array(rows),
        "receipt": 1 - 2 * history[:, 2],
        "index": np.array(index),
        "example": np.array(examples),
        "order": np.array(order),
    }


def synthetic(data):
    # Two orthogonal pairs in different display orders. Query is (4,3)/5.
    points = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])[data["order"] % 4]
    h = np.concatenate([points, np.broadcast_to([4, 3], (128, 1, 2))], axis=1)
    logits = np.zeros((16, 128, 2, 2))
    logits[1:7, :, 0, 1] = 1
    logits[7, :, 1, 0] = 1
    logits[8:14, :, 0, 0] = 1
    logits[9, :, 1, 0] = 2
    logits[14] = logits[8]
    mask = data["index"][:, 0] == 2
    logits[14, mask] = logits[9, mask]
    logits[15] = logits[8]
    return {
        "hidden": np.stack([h * 9, h * 2], axis=1).astype(np.float32),
        "logits": logits,
        "ordinaryError": np.zeros(24),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
    }


class TagReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.text = np.ones((6, 5, 128))

    def test_validate_and_reject_corruption(self):
        check.validate(self.data)
        for key in (
            "example",
            "historyExample",
            "index",
            "order",
            "receipt",
            "historyIndex",
        ):
            bad = self.data[key].copy()
            bad.flat[0] = "x" if bad.dtype.kind == "U" else 10
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.validate(dict(self.data, **{key: bad}))

    def test_project_individual_and_pooled(self):
        h = synthetic(self.data)["hidden"]
        actual = check.hidden_readers(self.data, h)
        want = np.array(
            [[1, 0.7], [-1, -0.7], [-0.2, -0.1], [0.2, 0.1], [0.6, 0.6], [0.8, 0.8]]
        )
        np.testing.assert_allclose(
            actual, np.repeat(want[:, :, None], 128, axis=2), atol=1e-13
        )
        np.testing.assert_array_equal(
            check.hidden_readers(self.data, np.ones_like(h)), 0
        )
        with self.assertRaises(ValueError):
            check.hidden_readers(self.data, h * 0)

    def test_order_and_three_votes(self):
        raw = synthetic(self.data)
        c, s, ok, d = check.readers(self.data, raw, self.text)
        self.assertTrue(ok)
        np.testing.assert_array_equal(d, 0)
        np.testing.assert_array_equal(c[:, 0], 0)
        np.testing.assert_array_equal(c[:, 1], -1)
        np.testing.assert_array_equal(c[1, 2], -1)
        np.testing.assert_array_equal(c[0, 2], 1)
        np.testing.assert_array_equal(c[:, 10], c[:, 8])
        np.testing.assert_array_equal(s, -1)
        raw["ordinaryLast"][0] += 1
        self.assertFalse(check.readers(self.data, raw, self.text)[2])

    def test_restoration_tie_change_below_logit_limit(self):
        raw = synthetic(self.data)
        raw["logits"][[8, 14, 15], 0] = 0
        raw["logits"][15, 0, 0, 0] = 1e-6
        self.assertFalse(check.readers(self.data, raw, self.text)[2])
        np.testing.assert_array_equal(
            check.vote(np.array([-2e-12, -1e-12, 0, 1e-12, 2e-12])), [-1, 0, 0, 0, 1]
        )

    def test_reselect_direct_control(self):
        index = self.data["index"]
        truth = 1 - 2 * index[:, 2]
        c = np.zeros((2, 6, 11, 128), np.int8)
        c[:, 0, 2] = truth
        c[:, 0, 5] = np.where(index[:, 0] == 2, -truth, truth)
        c[:, 0, 6] = np.where(index[:, 0] == 3, -truth, truth)
        x = check.expected(c, np.broadcast_to(-truth, (2, 128)), index)
        np.testing.assert_allclose(x["delta"], [[0.5, 1, 0.125]] * 2)
        np.testing.assert_array_equal(x["leave"][2:4, :, 2], 0)
        np.testing.assert_allclose(x["leave"][0, :, 2], 1 / 7)

    def test_verify_frozen_outputs(self):
        raw = synthetic(self.data)
        choice, shared, ok, _ = check.readers(self.data, raw, self.text)
        policy = dict(
            zip(
                ("choice", "shared", "passed"),
                (np.stack([v, v]) for v in (choice, shared, ok)),
                strict=True,
            )
        )
        score = check.expected(policy["choice"], policy["shared"], self.data["index"])
        args = (self.data, [raw, raw], policy, score)
        with (
            patch("rtm_repair_tagbank_check.physical", return_value=np.zeros(2)),
            patch.object(check, "strings", return_value=self.text),
        ):
            out = check.verify(*args)
            self.assertTrue(out["passed"])
            self.assertEqual(out["decisions"], 17152)
            score["leave"][1, 0, 0] += 0.01
            with self.assertRaisesRegex(ValueError, "comparison"):
                check.verify(*args)
            policy["shared"][0, 0] = 0
            with self.assertRaisesRegex(ValueError, "shared"):
                check.verify(*args)
