import unittest

import numpy as np
from rtm_repair_memodriftprobe_metrics import evaluate
from rtm_repair_memodriftprobe_policy import acquire, generate
from rtm_repair_memodriftprobe_verify import verify


class TestRebuild(unittest.TestCase):
    def test_trace(self):
        rng = np.random.default_rng(17)
        d = {
            "keys": rng.integers(2, size=(768, 8)),
            "transport": np.repeat("mcp", 768),
            "preferred": np.repeat("amber", 768),
            "target": rng.integers(6, 8, size=(32, 4, 2)),
        }
        world = generate(17)
        h = acquire(d, world, lambda t, s, p, m, l, q: m == 3)
        y = {"amount": rng.integers(6, 8, size=(2, 32, 4, 2, 19))}
        _, truth, regime, noise = world
        z = dict(
            truth=truth,
            regime=regime,
            noise=noise,
            **evaluate(d["target"], truth, y, h),
        )
        verify(d, y, h, z, world=world)
        h["receipts"][0, 3, 1] ^= 1
        with self.assertRaises(AssertionError):
            verify(d, y, h, z, world=world)
