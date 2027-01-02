"""Exercise both selection branches and a minimal decoder without experiment data."""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requires PyTorch") from exc
from rtm_repair_memorevoke_data import plan
from rtm_repair_memorevoke_run import Discount, collect, fingerprint
from rtm_repair_memorevoke_score import evaluate
from rtm_repair_memorevoke_text import TEST, TRAIN
from rtm_repair_memorevoke_verify import verify
from torch import nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Identity()
        self.lm_head = nn.Linear(12, 30, bias=False)
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[self.block])
        )

    def forward(self, input_ids, **kwargs):
        h = self.block(torch.nn.functional.one_hot(input_ids % 12, 12).float())
        return SimpleNamespace(logits=self.lm_head(h[:, -1:]))


def toy_tokens(text, add_special_tokens=True):
    return SimpleNamespace(input_ids=[ord(k) % 15 for k in text])


class Scope(unittest.TestCase):
    def test_paired_task(self):
        rng = np.random.default_rng(32)
        family = np.repeat(np.arange(16), 8)
        v = {}
        for head, table in (("train", TRAIN), ("test", TEST)):
            ix, y, t, text = plan(family // 8, np.array(table), 200)
            v[head + "Index"] = ix
            v[head + "Text"] = text
        d = {
            "language": np.tile(family // 8, 2),
            "bits": rng.integers(2, size=(256, 8, 5)),
            "conditions": np.array(["x"] * 256),
        }
        d["bits"][:, :, 4] = np.arange(8) % 2
        m = Discount(12)
        weights = {"slot_" + k: x.detach().numpy() for k, x in m.state_dict().items()}
        old = {
            "choice": np.full(256, 4),
            "states": np.tile(np.arange(8), (128, 1)),
            "partialchoice": rng.integers(8, size=128),
            "ids": np.arange(2),
            "x": rng.normal(size=(256, 8, 18)).astype("f"),
            "partialpeaks": rng.normal(size=(128, 5, 8)),
            "layer": np.asarray(0),
            "fingerprints": [fingerprint(m)],
            "kl": rng.random(120),
            "top": rng.integers(25, size=(120, 2)),
        }
        x = collect(Toy(), toy_tokens, d, v, old, weights, "cpu")
        eq = np.testing.assert_array_equal
        eq(x["testRow"], (old["partialchoice"][ix] == 0).astype(int))
        a = rng.integers(2, size=(376, 2)).astype(bool)
        z = {
            "keep": (np.arange(8) != old["partialchoice"][:, None])[None],
            "reply": rng.integers(2, size=(1, 128)),
            "group": family,
            "target": rng.integers(2, size=(128, 8)),
        }
        inv = np.argsort(2 * ix + y).reshape(128, 2)
        truth = verify(v, x, old, a, z, 0)
        score = evaluate(x, old, a, inv, z, 0, t)
        self.assertEqual(score.keys(), truth.keys())
        for k in score:
            np.testing.assert_allclose(score[k], truth[k], atol=1e-12, rtol=0)
        a[:256, 0] = y
        eq(verify(v, x, old, a, z, 0)["counts"][0], 128)
        a[:256, 0] = 1 - y
        eq(verify(v, x, old, a, z, 0)["counts"][0], 0)
