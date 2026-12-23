import unittest

import numpy as np
import rtm_repair_memodayreroute_data as data
import rtm_repair_memodayreroute_extra as extra
import rtm_repair_memodayreroute_policy as policy
import rtm_repair_memodayreroute_score as score
import rtm_repair_memodayreroute_verify as verify


def fixture():
    ep = extra.assignment()
    basis = np.repeat(np.eye(32), 2, axis=0)
    obs = {
        "origin": np.zeros((2, 32)),
        "coef": np.zeros((2, 32)),
        "scale": np.ones((2, 32)),
    }
    raw = {
        "pairs": np.repeat(basis[:, None], 2, axis=1),
        "states": np.repeat(basis[:, None], 4, axis=1),
        "refs": np.tile([1.0, -1.0], (64, 1)),
        "general": np.zeros((24, 4)),
        "checks": np.array([[8, 0], [8, 0]]),
        "latency": np.ones((3, 7, 32)),
        "scores": np.ones((3, 7, 64, 4)),
        "direct": np.ones((64, 4)),
    }
    raw["initial"] = np.broadcast_to(
        np.where(ep["address"] == np.arange(64), ep["address"], -1)[:, :, None],
        (3, 64, 4),
    ).copy()
    raw["chosen"] = np.broadcast_to(np.arange(64)[:, None], (3, 4, 64, 4)).copy()
    return obs, ep, raw


class RerouteTest(unittest.TestCase):
    def test_full_recovery_no_lift(self):
        obs, ep, raw = fixture()
        pol = policy.combine(obs, raw, ep)
        out = score.score(ep, pol, data.labels())
        result = verify.check(obs, ep, raw, pol, out, data.labels())
        np.testing.assert_array_equal(result["extraOnDisplaced"], [128, 0])
        self.assertTrue(result["retrieval"])
        self.assertFalse(result["improved"])
        self.assertFalse(result["unique"])
        self.assertTrue(result["preserved"])
        for row, key, ix in (
            (ep, "pools", (1, 0, 1)),
            (pol, "scores", (2, 0, 0, 1, 1)),
            (out, "ci", (1, 0, 2, 0)),
            (raw, "checks", (1, 1)),
            (raw, "initial", (1, 0, 1)),
        ):
            row[key][ix] += 1
            with self.assertRaises(AssertionError):
                verify.check(obs, ep, raw, pol, out, data.labels())
            row[key][ix] -= 1

    def test_invalid_order_all_slots(self):
        obs, ep, raw = fixture()
        raw["refs"] *= -1
        raw["initial"].fill(-1)
        raw["chosen"].fill(-1)
        pol = policy.combine(obs, raw, ep)
        self.assertTrue((pol["top"] == -1).all())
        self.assertTrue((pol["scores"][:, :, [1, 2, 3, 4, 5, 8]] == 1).all())
        self.assertFalse(score.score(ep, pol, data.labels())["retrieval"])

    def test_forbidden_cross_language(self):
        obs, ep, raw = fixture()
        ep["pools"][0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            policy.choices(obs, raw, ep)

    def test_nested_and_separate(self):
        _, ep, _ = fixture()
        for h, k in enumerate(data.WIDTHS):
            for i in range(64):
                pool = ep["pools"][h, i, :k]
                self.assertTrue(np.isin(ep["address"][:, i], pool).all())
                self.assertTrue((pool % 2 == i % 2).all())
                if h:
                    self.assertTrue(
                        np.isin(ep["pools"][h - 1, i, : k // 2], pool).all()
                    )
        with self.assertRaises(ValueError):
            data.build(np.zeros((32, 2, 8), str), set())
