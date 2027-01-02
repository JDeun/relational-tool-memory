import unittest

import numpy as np
import rtm_repair_axisprobe_data as source
from rtm_repair_axisprobe_check import individual, physical


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _toy(data):
    rng = np.random.default_rng(310)

    def draw(*shape):
        return rng.normal(size=(*shape, 12)).astype(np.float32)

    raw = {"head": draw(2), "gain": draw()}

    def capture(parts, state, tokens):
        raw[parts] = draw(64, 3)
        raw[state] = draw(64, 2)
        raw[tokens] = np.full((64, 2), 19)
        x, y, z = _unit(raw[parts].astype(float)).transpose(1, 0, 2)
        return np.stack((_unit(y - x), y, z), axis=1)

    history = capture("historyParts", "historyState", "historyTokens")
    group, language, _, variant = data["historyIndex"].T
    slot = group * 2 + language
    sign = data["receipt"]
    basis = _unit((np.array([1.0, -1.0]) @ raw["head"]) * raw["gain"])
    raw["axis"] = np.tile(basis, (8, 1))
    states = _unit(raw["historyState"].astype(float))
    contrast = (states[:, 0] - states[:, 1]) * sign[:, None]
    legacy = _unit((np.arange(8)[:, None] != group) @ contrast)
    raw["legacyAxis"] = legacy

    def panel(calibration):

        def key(k):
            return "calibration" + k[0].upper() + k[1:] if calibration else k

        query = capture(key("parts"), key("state"), key("tokens"))
        g, l = data[key("index")][:, :2].T
        match = slot[None, :] == (g * 2 + l)[:, None]

        def score(labels, mask):
            centers = [
                (
                    (match & mask & (labels == s)).astype(float)
                    @ history.reshape(64, -1)
                ).reshape(64, 3, -1)
                / (match & mask & (labels == s)).sum(1)[:, None, None]
                for s in (1, -1)
            ]
            mid = (centers[0] + centers[1]) / 2
            d = centers[0] - mid
            return np.clip(((query - mid) * d).sum(-1) / (d * d).sum(-1), -1, 1)

        n = 2 if calibration else 13
        scores = np.empty((n, 64, 3))
        projection = np.zeros((n, 64, 2))
        reference = np.zeros_like(projection)
        for stage in range(n):
            label = sign.copy()
            if stage in (2, 7):
                label *= -1
            if stage == 4:
                label[group == 4] *= -1
            if stage in (8, 9, 11, 12):
                label[variant == int(stage in (9, 12))] *= -1
            scores[stage] = score(label, True)
            if stage:
                projection[stage] = scores[stage, :, 0, None] * np.array([0.02, -0.02])
                cosine = legacy[g] @ basis if stage in (6, 7, 11, 12) else np.ones(64)
                reference[stage] = projection[stage] * cosine[:, None]
        raw[key("score")] = scores
        raw[key("delta")] = abs(projection)
        raw[key("projection")] = projection
        raw[key("headProjection")] = reference
        if not calibration:
            return np.stack([score(sign, variant == v)[:, 0] for v in (0, 1)], axis=1)
        return None

    panel(True)
    separately = panel(False)
    return raw, separately


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data = source.report()
        cls.raw, cls.separately = _toy(cls.data)

    def test_replay(self):
        errors = physical(self.data, self.raw)
        self.assertEqual(errors.shape, (8,))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(max(errors[:4]), 1e-12)
        self.assertLess(max(errors[4:]), 2e-6)
        np.testing.assert_allclose(
            individual(self.data, self.raw), self.separately, atol=1e-12, rtol=0
        )

    def test_bad_data(self):
        for name in (
            "index",
            "historyExample",
            "calibrationIndex",
            "prompt",
            "example",
            "receipt",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                damaged = np.roll(self.data[name], 1, axis=0)
                physical({**self.data, name: damaged}, self.raw)

    def test_axis_selection(self):
        for stage in (6, 7, 11, 12):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                fixed = self.raw["headProjection"].copy()
                fixed[stage] = self.raw["projection"][stage]
                physical(self.data, {**self.raw, "headProjection": fixed})

    def test_damaged_capture(self):
        for name, pos in (
            ("head", (1, 3)),
            ("gain", (2,)),
            ("legacyAxis", (6, 4)),
            ("axis", (7, 2)),
            ("calibrationHeadProjection", (1, 13, 1)),
            ("calibrationScore", (1, 10, 1)),
            ("delta", (5, 20, 1)),
            ("projection", (7, 18, 1)),
            ("headProjection", (0, 21, 0)),
            ("score", (8, 2, 0)),
            ("score", (9, 4, 1)),
            ("score", (10, 8, 2)),
            ("score", (11, 15, 2)),
            ("score", (12, 31, 0)),
        ):
            with self.subTest(name=name, pos=pos), self.assertRaises(ValueError):
                wrong = self.raw[name].copy()
                wrong[pos] += 1
                physical(self.data, {**self.raw, name: wrong})
