"""Synthetic checks for the three-sign identification and action experiment."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_gaugefix_verify as audit


def fixture():
    labels = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
    probes = {
        "observed": np.tile(np.stack([labels, -labels], axis=1), (8, 1, 1, 1)),
        "diagnosis": np.tile([[1, 1], [-1, -1]], (8, 1, 1)),
    }
    policy = {"plan": audit.src.plan(**probes), "calls": np.array([3, 3])}
    idx = np.array(list(np.ndindex(8, 2, 2, 8)))
    rng = np.random.default_rng(709201)
    idx = idx[rng.permutation(256)]
    y = 1 - 2 * idx[:, 2]
    choice = rng.integers(-1, 2, (2, 4, 15, 256), dtype=np.int8)
    choice[:, :, 9] = labels[:, 0, None] * y
    choice[:, :, 1] = y
    choice[:, :, 3] = 0
    return probes, policy, idx, choice


class GaugeVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probes, cls.policy, cls.idx, cls.choice = fixture()
        cls.table = audit.expected(cls.choice, cls.idx)

    def test_identity_and_cancellation(self):
        z = self.table
        np.testing.assert_array_equal(z["identity"][0, 0], [[0.86] * 3, [1.0] * 3])
        np.testing.assert_array_equal(z["identity"][4, 4, 1], [0, 1, 0])
        self.assertTrue(z["odd"][:, [3, 9]].all())
        self.assertFalse(z["odd"][:, 1].any())
        np.testing.assert_array_equal(z["action"][:, :, :, :, 3], 0.5)
        np.testing.assert_array_equal(z["semantic"][:, :, :, :, 1], 1.0)
        np.testing.assert_array_equal(z["semantic"][0, 4, 1, :, 9], 0)
        np.testing.assert_array_equal(z["action"][0, 4, 1, :, 9], 1)
        np.testing.assert_allclose(z["delta"], [[0.14, 0, 0]] * 2, atol=1e-13)
        np.testing.assert_allclose(z["leave"], np.tile(z["delta"], (8, 1, 1)))

    def test_exhaustive_noise(self):
        states = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
        y = 1 - 2 * self.idx[:, 2]
        for i, j in [(1, 3), (3, 2), (4, 1)]:
            for method, t in enumerate([0.14, [0, 0.1, 0.3, 0.5, 1][j]]):
                p = [0, 0.1, 0.3, 0.5, 1][i]
                semantic = np.zeros((2, 15, 256))
                action = np.zeros_like(semantic)
                identity = np.zeros(3)
                for e, a, b in product((1, -1), repeat=3):
                    prob = (
                        (1 - t if e > 0 else t)
                        * (1 - p if a > 0 else p)
                        * (1 - p if b > 0 else p)
                    )
                    state = states.index((e * a, e * b))
                    hit = y * self.choice[:, state]
                    semantic += prob * (1 + hit) / 2
                    action += prob * (1 + e * hit) / 2
                    identity += prob * np.array([e > 0, e == a == b, e == a == b == 1])
                for key, val in (
                    ("identity", identity),
                    ("semantic", semantic),
                    ("action", action),
                ):
                    np.testing.assert_allclose(
                        self.table[key][i, j, method], val, rtol=0, atol=1e-13
                    )

    def test_verify(self):
        result = audit.verify(
            {"index": self.idx},
            {"choice": self.choice},
            self.probes,
            self.policy,
            self.table,
        )
        self.assertEqual(result["plans"], 1024)
        self.assertEqual(result["maxError"], 0)
        for key in self.table:
            value = self.table[key].copy()
            value.flat[-1] = (
                1 - value.flat[-1] if key == "odd" else value.flat[-1] + 0.1
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(
                    {"index": self.idx},
                    {"choice": self.choice},
                    self.probes,
                    self.policy,
                    dict(self.table, **{key: value}),
                )

    def test_bad_plan(self):
        for packet in (self.probes, self.policy):
            for key, original in packet.items():
                altered = original.copy()
                altered.flat[0] *= -1
                items = [dict(self.probes), dict(self.policy)]
                items[int(packet is self.policy)][key] = altered
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit.check_plan(*items)

    def test_bad_choices_or_targets(self):
        with self.assertRaises(ValueError):
            audit.expected(self.choice + 1, self.idx)
        with self.assertRaises(ValueError):
            audit.expected(self.choice, self.idx[:, :3])
