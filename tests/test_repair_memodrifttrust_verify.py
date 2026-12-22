import unittest

import numpy as np
from rtm_repair_memodrifttrust_filter import infer
from rtm_repair_memodrifttrust_policy import acquire, generate
from rtm_repair_memodrifttrust_score import evaluate
from rtm_repair_memodrifttrust_verify import verify


class TestReconstruction(unittest.TestCase):
    def test_end_to_end(self):
        rng = np.random.default_rng(18)
        d = {
            "keys": rng.integers(2, size=(768, 8)),
            "target": rng.integers(6, 8, size=(32, 4, 2)),
            "transport": np.repeat("openapi", 768),
            "preferred": np.repeat("amber", 768),
        }
        y = {"amount": rng.integers(6, 8, size=(2, 32, 4, 2, 19))}
        _, truth, reverse, _, fault = env = generate(71)
        inputs, archive = acquire(d, env, lambda t, s, p, m, l, q: m == 3)
        h = dict(**inputs, archive=archive, **infer(**inputs))
        z = dict(
            truth=truth,
            reverse=reverse,
            noise=fault,
            **evaluate(d["target"], y["amount"], truth, reverse, h),
        )
        verify(d, y, h, z, env=env)
        h["review"][1, 3, 0] ^= 1
        with self.assertRaises(AssertionError):
            verify(d, y, h, z, env=env)
