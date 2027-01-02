"""R7982/83. Compare forced masks to independently zeroing one key block."""

import unittest

import numpy as np
import rtm_repair_memogatehold_run as p
import torch
from test_repair_memotransfercheck_run import Tail, tokenizer


class GateChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7982)
        torch.set_num_threads(1)
        self.tail = Tail()
        reader = p.transfer.previous.layer.Reader
        budget = p.r.size(reader(self.tail.width, "internal"))
        self.models = {
            path: p.r.select(self.tail.width, path, budget, reader).eval()
            for path in p.PATHS
        }
        self.weights = {
            path + "_" + name.replace(".", "_"): w.numpy().copy()
            for path, net in self.models.items()
            for name, w in net.state_dict().items()
        }
        self.weights["params"] = np.array(
            [p.r.size(net) for net in self.models.values()]
        )
        self.keys = torch.randn(1024, 3, 19)
        self.keys[1::2] = -self.keys[::2]
        text = np.arange(1024).astype(str)
        clean = np.arange(1024).reshape(-1, 4, 2)[:, [0, 3]].ravel()
        self.d = {
            "profiles": p.r.src.TRUST,
            "testKey": self.keys.numpy(),
            "testText": text,
            "general": text[:120],
        }
        for k in ("repaired", "repairedCheck"):
            self.d[k + "Key"] = self.d["testKey"][clean]
            self.d[k + "Text"] = text[clean]

    @torch.no_grad()
    def test_actions(self):
        raw = p.capture(self.tail, tokenizer, self.d, self.weights, "cpu")
        for k, w in self.weights.items():
            np.testing.assert_array_equal(w, raw[k])
        self.assertEqual(raw["maskedControl"].shape, (2, 3, 2, 120, 4))
        np.testing.assert_array_equal(raw["maskedControl"][..., 0], 0)
        self.assertEqual(raw["dropLogits"].shape, (3, 64, 2, 2, 2, 2, 3, 2))
        self.assertNotIn("loss", raw)
        for k in ("liveError", "restoreError", "restoreCheckError", "replayError"):
            self.assertLess(raw[k].max(), 1e-6)
        rec = self.tail.collect(torch.arange(120)[:, None])
        idx = 2 * ((torch.arange(120) * 37) % 512)
        for slot in (None, 0, 1):
            masked = self.keys.clone()
            if slot is not None:
                masked[:, slot] = 0
            expected = p.r.general(
                self.tail, rec, rec, self.models["internal"], masked, idx, "cpu"
            )
            actual = raw["control"] if slot is None else raw["maskedControl"][slot]
            np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.array_equal(*raw["maskedControl"]))

    @torch.no_grad()
    def test_changed_disabled_reference(self):
        rec = self.tail.collect(torch.arange(120)[:, None])
        raw = {"controlRows": 2 * np.arange(120), "control": np.zeros((3, 2, 120, 4))}
        raw["control"][..., 0] = 1e-4
        with self.assertRaises(AssertionError):
            p.masked_control(
                self.tail, rec, rec, self.models["internal"], self.d, raw, "cpu"
            )
