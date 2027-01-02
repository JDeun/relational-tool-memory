"""Inference-only reader restoration and synthetic transfer panel."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memotransfercheck_run as p
import torch
from test_repair_memocalc_run import Toy


class Tail(Toy):
    cap = None

    def head(self, x):
        return x

    def collect(self, ids):
        h = ids[:, :1].float().remainder(11).expand(-1, self.width) / 10 + 0.2
        skip = h / 5
        aux = -h / 7
        final = self.replay(h, skip, aux)
        return {
            "h": h,
            "skip": skip,
            "aux": aux,
            "final": final,
            "logits": self.project(final),
        }

    def live(self, ids, delta):
        r = self.collect(ids)
        final = self.replay(r["h"] + delta, r["skip"], r["aux"])
        return self.project(final), delta.norm(dim=-1)


def tokenizer(x, add_special_tokens):
    return SimpleNamespace(input_ids=[int(x)])


class Frozen(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(284)
        torch.set_num_threads(1)
        self.t = Tail()
        reader = p.previous.layer.Reader
        r = p.r
        budget = r.size(reader(self.t.width, "internal"))
        self.models = {
            k: r.select(self.t.width, k, budget, reader).eval() for k in p.PATHS
        }
        self.w = {
            k + "_" + tag.replace(".", "_"): a.numpy().copy()
            for k, net in self.models.items()
            for tag, a in net.state_dict().items()
        }
        self.w["params"] = np.array([r.size(net) for net in self.models.values()])
        self.w["loss"] = np.full((7, 80), np.nan)
        self.w["logits"] = np.full((1,), np.nan)

    @torch.no_grad()
    def test_restored_readout(self):
        models, arrays = p.restore(self.w, self.t.width, "cpu")
        self.assertEqual(tuple(models), p.PATHS)
        self.assertTrue(all(not net.training for net in models.values()))
        self.assertFalse(
            any(w.requires_grad for net in models.values() for w in net.parameters())
        )
        self.assertNotIn("loss", arrays)
        self.assertNotIn("logits", arrays)
        rec = self.t.collect(torch.arange(8).reshape(-1, 1))
        key = torch.randn(8, 3, 19)
        a = p.r.measure(self.t, rec, self.models, key, "cpu")
        b = p.r.measure(self.t, rec, models, key, "cpu")
        for before, after in zip(a[:-1], b[:-1], strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_bad_state(self):
        tag = "internal_condition_weight"
        value = self.w[tag]
        for bad in (value[1:], value.astype(float), np.full_like(value, np.nan)):
            with self.assertRaises(ValueError):
                p.restore({**self.w, tag: bad}, self.t.width, "cpu")
        with self.assertRaises(KeyError):
            p.restore({}, self.t.width, "cpu")
        with self.assertRaises(ValueError):
            p.restore({**self.w, "wide_unused_weight": value}, self.t.width, "cpu")
        with self.assertRaises(AssertionError):
            p.restore({**self.w, "params": self.w["params"] + 1}, self.t.width, "cpu")

    @torch.no_grad()
    def test_transfer_without_training_arrays(self):
        text = np.arange(1024).astype(str)
        key = np.random.default_rng(812).normal(size=(1024, 3, 19))
        key[1::2] = -key[::2]
        clean = np.arange(1024).reshape(-1, 4, 2)[:, [0, 3]].ravel()
        d = {
            "testText": text,
            "testKey": key,
            "general": text[:120],
            "profiles": p.r.src.TRUST,
        }
        for kind in ("repaired", "repairedCheck"):
            d[kind + "Text"] = text[clean]
            d[kind + "Key"] = key[clean]
        with (
            patch.object(p.r, "fit", side_effect=AssertionError("No training")),
            patch.object(p.previous, "fit", side_effect=AssertionError("No training")),
        ):
            x = p.capture(self.t, tokenizer, d, self.w, "cpu")
        self.assertFalse(set(x) & {"loss", "trainError", "trainTime", "trainBaseTime"})
        for k in self.w.keys() - {"loss", "logits"}:
            np.testing.assert_array_equal(x[k], self.w[k])
        self.assertEqual(x["logits"].shape, (3, 64, 2, 2, 2, 2, 8, 2))
        self.assertEqual(x["control"].shape, (3, 2, 120, 4))
        np.testing.assert_array_equal(x["control"][..., 0], 0)
        self.assertEqual(x["channelNorm"].shape, (3, 1024, 3))
        self.assertEqual(x["dropLogits"].shape, (3, 64, 2, 2, 2, 2, 3, 2))
        rec = self.t.collect(torch.arange(1024).reshape(-1, 1))
        for j in range(3):
            masked = torch.tensor(key, dtype=torch.float32)
            masked[:, j] = 0
            scores = p.r.measure(self.t, rec, self.models, masked, "cpu")[0][:, :, 0]
            np.testing.assert_allclose(
                x["dropLogits"][..., j, :].reshape(3, 1024, 2),
                scores.numpy(),
                atol=1e-7,
            )
        for k in ("liveError", "restoreError", "restoreCheckError", "replayError"):
            self.assertLessEqual(x[k].max(), 1e-6)
        np.testing.assert_array_equal(x["restored"], x["restoredCheck"])
