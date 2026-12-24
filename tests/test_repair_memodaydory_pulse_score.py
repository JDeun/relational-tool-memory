"""End-to-end checks with fictitious timings, labels, and tiny model weights."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_pulse_model import Pulse
from rtm_repair_memodaydory_pulse_score import check, diagnostics, evaluate
from test_repair_memodaydory_compact import toy


def example():
    cfg, w, maps = toy(torch.float32)
    net = Pulse(cfg, w)
    tokens = torch.tensor([[1, 3, 2, 4, 7, 5, 9], [1, 3, 2, 6, 7, 5, 9]] * 4)
    marks = torch.tensor([[6, 1, 2], [6, 2, 1]] * 4)
    params = {1: "directX", 2: "directZ", 3: "directX", 4: "rtm", 11: "directX"}
    score, diag, vec, trace = [], [], [], []
    with patch.object(core, "YN", (1, 2)):
        for arm in range(12):
            s, d = net.evaluate(tokens, marks, arm, maps.get(params.get(arm)))
            score.append(s.numpy().reshape(4, 2))
            diag.append(d.numpy())
            trace.append(net.diagnostic_ns)
            if arm in (8, 9):
                vec.append(net.final_delta.numpy())

    def stack(a):
        return np.repeat(np.stack(a)[:, None], 8, axis=1)

    return {
        "order": np.tile(np.arange(12), (8, 1)),
        "lengths": np.full((8, 8), 7, np.int64),
        "scores": stack(score),
        "diag": stack(diag),
        "last_vector": stack(vec),
        "trace_ns": np.tile(np.array(trace)[:, None], (1, 8)),
        "position": np.full((8, 8), 3, np.int64),
        "peak": np.full((12, 8), 10000, np.int64),
        "baseline": np.full((12, 8), 5000, np.int64),
        "ns": np.arange(96, dtype=np.int64).reshape(12, 8) + 10**10,
    }


class Score(unittest.TestCase):
    def test_postseal(self):
        raw = example()
        trace = diagnostics(raw)
        self.assertLess(trace["maxComponentError"], 1e-6)
        self.assertEqual(trace["nonzeroEvent"][8], 0)
        self.assertEqual(trace["nonzeroEvent"][9], 64)
        target = np.tile([[[1, 0], [1, 0], [0, 0], [0, 0]]], (8, 1, 1)).astype(bool)
        english = np.tile([True, False, True, False], (8, 1))
        args = (raw, target, target[..., 0] != target[..., 1], english)
        card = evaluate(*args)
        self.assertTrue(check(*args, raw["order"], card)["reproduced"])
        with self.assertRaises(ValueError):
            check(*args, raw["order"], {**card, "cost": not card["cost"]})

    def test_bad_diagnostics(self):
        raw = example()
        for k in ("trace_ns", "last_vector", "diag", "position"):
            bad = raw[k].copy()
            bad.flat[0] += 2
            with self.assertRaises((ValueError, AssertionError)):
                diagnostics({**raw, k: bad})
        flipped = raw["last_vector"].copy()
        flipped[0] *= -1
        with self.assertRaises(AssertionError):
            diagnostics({**raw, "last_vector": flipped})
