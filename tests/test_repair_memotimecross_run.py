"""Verify crossed and fixed exposures and the live switch with a small decoder."""

import unittest

import numpy as np

try:
    __import__("torch")
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requires PyTorch") from exc

import rtm_repair_memotimecross_traintext as train
from rtm_repair_memotimecross_data import grid, pair
from rtm_repair_memotimecross_layer import History
from rtm_repair_memotimecross_run import Discount, collect, fingerprint
from test_repair_memobindroles_trial import Toy, toy_tokens


class Crossed(unittest.TestCase):
    def test_passes(self):
        rng = np.random.default_rng(8315)
        model = Discount(12)
        ids, labels, text, fixed = pair(grid(train), np.arange(128), 700)
        self.assertEqual((len(set(text)), len(set(fixed))), (512, 64))
        d = {
            "trainIndex": ids,
            "trainText": text,
            "matchedText": fixed,
            "labels": labels,
            "testText": text,
            "testIndex": ids,
        }
        base = {
            "conditions": np.array(["x"] * 256),
            "language": np.arange(256) % 128 // 64,
            "bits": rng.integers(2, size=(256, 8, 5)),
        }
        raw = {
            "layer": np.asarray(0),
            "fingerprints": [fingerprint(model)],
            "states": np.tile(np.arange(8), (128, 1)),
            "partialchoice": np.arange(128) % 8,
            "ids": np.arange(2),
            "partialmask": np.arange(8) <= (np.arange(128)[:, None] % 2),
            "partialpeaks": rng.random((128, 5, 8)),
        }
        prior = {"slot_" + k: v.detach().numpy() for k, v in model.state_dict().items()}
        z = collect(Toy(), toy_tokens, base, d, raw, prior, "cpu")
        eq = np.testing.assert_array_equal
        eq(z["maxDiff"], 0)
        eq(z["testRow"], np.where(raw["partialchoice"][ids] <= 2, 3, 2))
        eq(z["omit"][:, 0], z["allow"] & (ids % 2 == 1))
        eq(z["access"][:, 0], np.where(z["allow"], ids, -1))
        eq(z["omit"][:, 5:], False)
        eq(z["logits"][:, 0], z["logits"][:, 2])
        self.assertTrue(z["allow"].any() and not z["allow"].all())
        eq(z["scores"][~z["allow"]], 0)
        history = History(raw)
        chosen = np.array([0, 1])
        for arm in ("select", "noQuery", "slot"):
            context, omit = history.fetch(chosen, 1, arm)
            eq(omit, [False, arm != "slot"])
            eq(
                context[:, :8],
                raw["partialpeaks"][chosen, [0, 0 if arm == "slot" else 2]],
            )
        with self.assertRaises(ValueError):
            history.fetch(np.array([-1]), 1, "select")
