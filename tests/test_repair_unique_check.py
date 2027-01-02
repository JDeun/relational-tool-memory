import unittest

import numpy as np
import rtm_repair_unique_data as source
from rtm_repair_unique_check import individual, physical


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _toy(data):
    rng = np.random.default_rng(8931)

    def draw(*shape):
        return rng.normal(size=(*shape, 10)).astype("f")

    beta = rng.normal(size=(8, 3, 7))
    raw = {
        "head": draw(2),
        "gain": draw(),
        "historyParts": draw(64, 3),
        "historyState": draw(64, 2),
        "historyTokens": np.full((64, 2), 25),
        "parts": draw(256, 3),
        "state": draw(256, 2),
        "tokens": np.full((256, 2), 29),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
        "ordinaryError": np.zeros(24),
    }
    direction = _unit((np.array([1.0, -1.0]) @ raw["head"]) * raw["gain"])
    raw["axis"] = np.tile(direction, (8, 1))

    def keys(name):
        k = _unit(raw[name].astype(float))
        k[:, 0] = _unit(k[:, 1] - k[:, 0])
        return k

    history = keys("historyParts")
    query = keys("parts")
    group, lang = data["index"][:, :2].T
    g, l, _, v = data["historyIndex"].T
    belongs = (group[:, None] == g) & (lang[:, None] == l)

    def score(sign, subset=True):
        weights = (belongs & subset).astype(float)
        weights /= weights.sum(1, keepdims=True)
        mid = (weights @ history.reshape(64, -1)).reshape(256, 3, -1)
        d = ((weights * sign) @ history.reshape(64, -1)).reshape(256, 3, -1)
        return np.clip(((query - mid) * d).sum(-1) / (d * d).sum(-1), -1, 1)

    single = np.stack([score(data["receipt"], v == j)[:, 0] for j in (0, 1)], axis=1)
    raw["score"] = np.empty((11, 256, 3))
    raw["projection"] = np.zeros((11, 256, 2))
    for stage in range(11):
        signs = data["receipt"].copy()
        if stage in (2, 6):
            signs *= -1
        elif stage in (3, 4, 7, 8):
            signs[v == int(stage in (4, 8))] *= -1
        elif stage == 9:
            signs[g == 2] *= -1
        values = score(signs)
        raw["score"][stage] = values
        if stage == 0:
            continue
        strength = values[:, 0]
        if stage >= 5:
            state = (
                (stage - 5)
                if stage <= 8
                else ((group == 2).astype(int) if stage == 9 else 0)
            )
            h = data["character"][state, np.arange(256)]
            z = np.einsum("ij,ij->i", np.column_stack([values, h]), beta[group, 1, 1:5])
            strength = 2 / (1 + np.exp(-z)) - 1
        raw["projection"][stage] = strength[:, None] * np.array([0.02, -0.02])
    raw["delta"] = abs(raw["projection"])
    return raw, beta, single


class UniqueWrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data = source.report()
        cls.raw, cls.beta, cls.single = _toy(cls.data)

    def test_reconstruction(self):
        err = physical(self.data, self.raw, self.beta)
        self.assertEqual(err.shape, (6,))
        self.assertEqual(err.dtype, np.float64)
        self.assertLess(max(err[:3]), 1e-10)
        self.assertLess(max(err[3:5]), 2e-6)
        self.assertEqual(err[5], 0)
        np.testing.assert_allclose(
            individual(self.data, self.raw), self.single, atol=1e-12, rtol=0
        )

    def test_disallow_input_or_character_change(self):
        for name in ("history", "general", "prompt", "example", "index", "character"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                changed = np.roll(self.data[name], 1, axis=0)
                physical({**self.data, name: changed}, self.raw, self.beta)

    def test_composite_uses_only_frozen_direct_slopes(self):
        irrelevant = self.beta.copy()
        irrelevant[:, 0] = 0
        irrelevant[:, 2] = 0
        irrelevant[:, 1, [0, 5, 6]] = 100
        physical(self.data, self.raw, irrelevant)
        irrelevant[:, 1, 4] += 1
        with self.assertRaises(ValueError):
            physical(self.data, self.raw, irrelevant)

    def test_reject_wrong_write(self):
        row = np.flatnonzero(self.data["index"][:, 0] == 2)[0]
        for name, pos in (
            ("head", (0, 1)),
            ("gain", (2,)),
            ("historyParts", (2, 1, 3)),
            ("score", (3, 17, 1)),
            ("score", (9, row, 2)),
            ("tokens", (25, 1)),
            ("projection", (5, 127, 1)),
            ("projection", (9, row, 0)),
            ("projection", (10, 93, 0)),
            ("delta", (0, 212, 0)),
            ("delta", (8, 182, 1)),
        ):
            with self.subTest(name=name, pos=pos), self.assertRaises(ValueError):
                wrong = self.raw[name].copy()
                wrong[pos] += 1
                physical(self.data, {**self.raw, name: wrong}, self.beta)

    def test_report_bypass_failure_or_reject_missing_rows(self):
        damaged = {
            **self.raw,
            "ordinaryError": np.full(24, 0.03),
            "ordinaryLast": np.arange(24) + 1,
        }
        self.assertEqual(physical(self.data, damaged, self.beta)[-1], 0.03)
        with self.assertRaises(ValueError):
            physical(self.data, {**damaged, "ordinaryLast": np.arange(23)}, self.beta)
