"""Exercise the internal reader and neutral de-duplication with a tiny decoder."""

import unittest

import numpy as np

try:
    __import__("torch")
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requires PyTorch") from exc
from rtm_repair_memopair_support import table
from rtm_repair_memotwin_bound import audit
from rtm_repair_memotwin_data import simulate
from rtm_repair_memotwin_layer import mask, questions
from rtm_repair_memotwin_run import Writer, collect
from test_repair_memobindroles_trial import Toy, toy_tokens


class TestTwin(unittest.TestCase):
    def test_branches(self):
        y = np.repeat(table(), 8, axis=0)
        y[np.arange(64), np.arange(64) % 8] ^= 1
        support, choice, follow = questions(y)
        z = audit(y)
        eq = np.testing.assert_array_equal
        eq(support, z["support"])
        eq(choice, z["choice"])
        eq(follow, z["follow"])
        rev = questions(1 - y)
        eq(rev[0], ~support)
        eq(rev[1], choice)
        for b in (0, 1):
            one = mask(support, choice, follow, f"one{b}")
            stale = mask(support, choice, follow, f"stale{b}")
            eq(one.sum(1), 2)
            eq(stale, mask(*rev, f"one{b}"))
            eq(one | stale, mask(support, choice, follow, f"free{b}"))
            for second in (0, 1):
                resolved = mask(support, choice, follow, f"both{b}{second}")
                eq(resolved.sum(1), 1)
                eq(resolved & ~one, False)

    def test_equal_receipts(self):
        y, bits = simulate(np.arange(128) // 8, np.arange(128) % 8)
        prior = {
            "slot_" + k: v.detach().numpy() for k, v in Writer(12).state_dict().items()
        }
        prior.update(
            trainLabel=np.arange(128) % 8, ids=np.array([3, 4]), layer=np.asarray(0)
        )
        data = {
            "bits": np.concatenate([bits, bits]),
            "episode": y,
            "language": np.arange(256) % 128 // 64,
            "conditions": np.array([f"Input {i}" for i in range(256)]),
            "general": ["Simple", "Test"],
        }
        out = collect(Toy(), toy_tokens, data, prior, "cpu")
        eq = np.testing.assert_array_equal
        eq(out["testLogits"].shape, (128, 8, 14, 2))
        eq(out["blindLogits"].shape, (32, 8, 2, 2))
        eq(out["testLogits"][:, :, 0], out["testLogits"][:, :, 2])
        eq(out["generalMax"], 0)
