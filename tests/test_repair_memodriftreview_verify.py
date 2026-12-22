import unittest

import numpy as np
from rtm_repair_memodriftreview_filter import choose
from rtm_repair_memodriftreview_policy import capture, generate
from rtm_repair_memodriftreview_score import evaluate, repair
from rtm_repair_memodriftreview_verify import verify


class TestReview(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(37)
        d = {
            "keys": rng.integers(2, size=(768, 8)),
            "transport": ["mcp"] * 768,
            "preferred": ["amber"] * 768,
            "target": rng.integers(6, 8, size=(32, 4, 2)),
        }
        y = {"amount": rng.integers(6, 8, size=(2, 32, 4, 2, 19))}
        env = generate(7)
        h = capture(d, env, lambda t, s, p, m, l, q: m == 3, choose)
        exact, states = repair(h)
        z = dict(
            exact=exact,
            states=states,
            trajectory=env[1],
            noise=env[3],
            **evaluate(d["target"], y["amount"], env[1][:, -1], states),
        )
        verify(d, y, h, z, env=env)
        z["interval"][0, 1] += 0.002
        with self.assertRaises(AssertionError):
            verify(d, y, h, z, env=env)
