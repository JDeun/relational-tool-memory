"""Exercise real per-row selection with both a strict store and a tiny decoder."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requires PyTorch") from exc
from rtm_repair_memopair_support import table
from rtm_repair_memoreadfirst_layer import Values, delayed
from rtm_repair_memoreadfirst_run import collect, fingerprint
from test_repair_memobindroles_trial import Toy, toy_tokens


class Pick:
    def __init__(self, keep):
        self.keep = keep

    def __call__(self, obs):
        return (None, None, torch.tensor(self.keep))


class Strict:
    def __init__(self):
        self.reads = []

    def fetch(self, requests, bit):
        np.testing.assert_array_equal(requests, [5, 7])
        self.reads.append(requests)
        return np.zeros((2, 13)), np.eye(8)[:2]


class TestDeferred(unittest.TestCase):
    def test_only_allowed_are_loaded(self):
        net = Toy()
        store = Strict()
        bits = torch.ones(4, 5)
        seq = torch.arange(24).reshape(4, 6)
        bounds = torch.tensor([[1, 3, 5]] * 4)
        for keep in ([False, True, True, False], [False] * 4):
            result, info = delayed(
                net,
                net.block,
                Values(12),
                Pick(keep),
                store,
                seq,
                bounds,
                np.array([3, 5, 7, 9]),
                bits,
                0,
                "pool",
            )
            np.testing.assert_array_equal(
                info[3].numpy(), np.where(keep, [3, 5, 7, 9], -1)
            )
            self.assertTrue(
                torch.equal(result[~info[2]], net(seq).logits[~info[2], -1])
            )
        self.assertEqual(len(store.reads), 1)

    def test_replay(self):
        rng = np.random.default_rng(13)
        model = Values(12)
        fitted = {
            "directions": rng.normal(size=(12, 2)),
            "threshold": np.asarray(-2.0),
            "center": rng.normal(size=12),
        }
        d = {
            "testText": np.tile(
                [
                    "Today use it. Yesterday skip it.",
                    "Today skip it. Yesterday use it.",
                ],
                16,
            ),
            "mate": np.arange(32) ^ 1,
            "testIndex": np.arange(32) // 2,
        }
        base = {
            "conditions": np.array(["x"] * 256),
            "language": np.zeros(256, int),
            "bits": rng.integers(2, size=(256, 8, 5)),
        }
        raw = {
            "layer": np.asarray(0),
            "fingerprints": [fingerprint(model)],
            "states": np.tile(np.arange(8), (128, 1)),
            "partialchoice": np.arange(128) % 8,
            "ids": np.arange(2),
            "sim": rng.random((128, 80)),
            "observed": np.tile(table(), (128, 10, 1)),
            "partialpeaks": rng.random((128, 5, 8)),
        }
        prior = {"slot_" + k: v.detach().numpy() for k, v in model.state_dict().items()}
        for sign in (1, -1):
            fitted["directions"][:, 1] = sign * fitted["directions"][:, 0]
            z = collect(Toy(), toy_tokens, base, d, raw, prior, fitted, "cpu")
            np.testing.assert_array_equal(z["maxDiff"], 0)
            np.testing.assert_array_equal(z["allow"], sign == 1)
            np.testing.assert_array_equal(
                z["row"], np.where(raw["partialchoice"][d["testIndex"]] < 2, 2, 1)
            )
