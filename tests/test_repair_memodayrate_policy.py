import unittest

import numpy as np
import rtm_repair_memodayrate_policy as policy
from test_repair_memodayrate_verify import capture


class TestRatePolicy(unittest.TestCase):
    def setUp(self):
        self.obs = policy.data.read(9024)
        self.ep = policy.data.read(9025)
        self.ref = h, y, p = policy.replay(self.obs)
        shape = (5, 4, 64, 4)
        mid = np.zeros(shape)
        mid[..., :2] = 1
        conf = np.array([0.60, 0.70, 0.60, 0.70, 0.70])[:, None, None]
        early = (np.maximum(p, 1 - p) >= conf)[..., None] & (mid >= 0.75)
        scores = np.where(early, mid, -1)
        scores[2] = np.where(early[2], mid[2], 1)
        self.raw = (
            capture()
            | self.ep
            | {
                "score": scores,
                "pred": (scores > 0).astype(int),
                "early": early,
                "mid": mid,
                "tokens": np.ones(shape, dtype=int),
                "history": np.stack([h] * 5),
                "observed": np.stack([y] * 5),
                "prob": p.copy(),
                "shifts": np.array([[0] * 64] + [[2] * 64] * 4),
                "routeMs": np.ones((5, 4)),
                "sqlMs": np.ones((5, 4)),
            }
        )

    def test_consistent(self):
        out = policy.validate(self.raw, self.ep, self.ref)
        self.assertEqual(out["inputTokens"], 1024)
        self.assertEqual(out["paddedTokens"], 1024)
        self.assertEqual(out["depthChanged"], 0)

    def test_detect_mismatch(self):
        for key in ("shifts", "pred", "tokens", "history", "prob", "latency"):
            raw = self.raw.copy()
            raw[key] = raw[key].copy()
            raw[key].flat[-2 if key != "latency" else 0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                policy.validate(raw, self.ep, self.ref)

    def test_detect_latency(self):
        self.raw["sqlMs"][0, 0] = 10000
        with self.assertRaises(ValueError):
            policy.validate(self.raw, self.ep, self.ref)
