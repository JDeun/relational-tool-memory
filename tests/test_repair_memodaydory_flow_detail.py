"""Synthetic tests of score crossings and comparisons on shared survivors."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_flow_detail import diagnostics


def fixture():
    layout = np.arange(32).reshape(8, 4)
    y = np.ones((8, 4, 2), bool)
    y[:, :2, 1] = False
    template = np.zeros((19, 8, 8), np.float32)
    raw = {k: template.copy() for k in ("score", "orientation", "amplitude")}
    raw["raw"] = np.zeros((19, 8, 4), np.float32)
    raw["raw"][11:, 0] = [0.125, -0.25, 0.0, 0.5]
    raw["amplitude"][11, 0, :4] = 0.1
    raw["orientation"][:, 0, 1] = 0.25
    raw["score"][11:, 0, 2] = -0.25
    raw["score"][[11, 17], 0, 0] = 0.25
    strong = abs(raw["score"]) >= 0.25
    strong[17] = False
    sent = np.zeros_like(strong)
    sent[11:, 0, 3] = True
    sent[17] = False
    pending = ~(strong | sent)
    tail = np.where(pending, np.float32(-2), np.float32(0))
    tail[11, 0, 1] = 1
    final = tail.copy()
    final[13, 0, 1] = 1
    bits = final > 0
    bits[strong] = raw["score"][strong] > 0
    raw.update(
        strong=strong, sent=sent, pending=pending, tail=tail, final=final, bits=bits
    )
    return raw, y, layout


class TestFlowDetail(unittest.TestCase):
    def test_crossings_actions_and_shared_tail(self):
        raw, y, layout = fixture()
        result = diagnostics(raw, y, layout)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["paired"]["hits"], result["relative"]["hits"])
        self.assertEqual(len(result["paired"]["hits"]), 19)
        self.assertEqual(result["relative"]["changed"][11], 0)
        bands = result["bands"]
        self.assertEqual(
            [bands[k]["pairs"] for k in ("weak", "accepted", "zero")], [1, 2, 29]
        )
        weak = bands["weak"]["arms"]
        self.assertEqual(weak["11"]["crossedUp"], 1)
        self.assertEqual(weak["11"]["crossedDown"], 1)
        self.assertEqual(weak["12"]["thresholdDiff"], 1)
        self.assertEqual(weak["12"]["differentExitFlips"], 1)
        self.assertEqual(weak["12"]["jointPending"], 1)
        self.assertEqual(weak["12"]["tail"]["mae"], 3)
        self.assertEqual(weak["12"]["final"]["signFlips"], 1)
        self.assertEqual((weak["12"]["gains"], weak["12"]["losses"]), (1, 1))
        self.assertEqual(weak["13"]["tail"]["signFlips"], 1)
        self.assertEqual(weak["13"]["final"]["signFlips"], 0)
        accepted = bands["accepted"]["arms"]
        self.assertEqual(accepted["11"]["sent"], 1)
        self.assertEqual(accepted["17"]["thresholdDiff"], 0)
        self.assertEqual(accepted["17"]["actionDiff"], 2)
        self.assertEqual(accepted["17"]["pending"], 4)
        self.assertFalse(raw["final"][~raw["pending"]].any())

    def test_empty_intersection_and_invalid_traces(self):
        raw, y, layout = fixture()
        raw["strong"][12] = True
        raw["sent"][12] = raw["pending"][12] = False
        raw["tail"][12] = raw["final"][12] = 0
        result = diagnostics(raw, y, layout)
        self.assertIsNone(result["pendingLogLoss"]["12"])
        self.assertIsNone(result["bands"]["overall"]["arms"]["12"]["tail"]["mae"])
        raw["sent"][12, 0, 0] = True
        with self.assertRaises(ValueError):
            diagnostics(raw, y, layout)
        raw, y, layout = fixture()
        raw["bits"][0, 0, 0] ^= True
        with self.assertRaises(ValueError):
            diagnostics(raw, y, layout)
