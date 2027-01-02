import unittest

import numpy as np
import rtm_repair_iodelta_data as source
from rtm_repair_iodelta_check import physical


def _unit(array):
    x = array.astype(float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _toy(data):
    rng = np.random.default_rng(708)
    raw = {}

    def draw(prefix):
        parts, state, tokens = (
            (prefix + "Parts", prefix + "State", prefix + "Tokens")
            if prefix
            else ("parts", "state", "tokens")
        )
        raw[tokens] = np.full((64, 2), 31)
        raw[state] = rng.normal(size=(64, 2, 9)).astype("f")
        raw[parts] = rng.normal(size=(64, 3, 9)).astype("f")
        keys = _unit(raw[parts])
        keys[:, 0] = _unit(keys[:, 1] - keys[:, 0])
        return keys

    history = draw("history")
    displays = _unit(raw["historyState"])
    contrast = (displays[:, 0] - displays[:, 1]) * data["receipt"][:, None]
    group, lang = data["historyIndex"][:, :2].T
    raw["axis"] = _unit(np.stack([contrast[group != g].mean(0) for g in range(8)]))
    for prefix, index, score_name, delta_name, n in (
        ("calibration", "calibrationIndex", "calibrationScore", "calibrationDelta", 2),
        ("", "index", "score", "delta", 8),
    ):
        query = draw(prefix)
        scores = np.empty((n, 64, 3))
        projection = np.zeros((n, 64, 2))
        for stage, i in np.ndindex(n, 64):
            g, l = data[index][i, :2]
            same = (group == g) & (lang == l)
            sign = data["receipt"].copy()
            if stage in (2, 7) or (stage == 4 and g == 4):
                sign *= -1
            pos, neg = (history[same & (sign == s)].mean(0) for s in (1, -1))
            mid = (pos + neg) / 2
            d = (pos - neg) / 2
            scores[stage, i] = np.clip(
                ((query[i] - mid) * d).sum(-1) / (d * d).sum(-1), -1, 1
            )
            if stage:
                # Signed fractions before rounding the written residual to FP32.
                step = 0.02 * scores[stage, i, 0 if stage < 6 else 2]
                projection[stage, i] = (step, -step)
        raw[score_name] = scores
        raw[delta_name] = abs(projection)
        raw["calibrationProjection" if prefix else "projection"] = projection
    return raw


class CheckPhysical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data = source.report()
        cls.raw = _toy(cls.data)

    def test_reconstruction(self):
        err = physical(self.data, self.raw)
        self.assertEqual(err.dtype, np.float64)
        self.assertEqual(err.shape, (7,))
        self.assertLess(max(err[:3]), 1e-12)
        self.assertLess(max(err[3:]), 2e-6)

    def test_examples_and_order(self):
        for name in (
            "receipt",
            "historyIndex",
            "history",
            "historyExample",
            "calibrationIndex",
            "calibration",
            "calibrationExample",
            "index",
            "prompt",
            "example",
            "outputs",
            "signal",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                wrong = self.data[name].copy()
                wrong.flat[0] = "" if wrong.dtype.kind == "U" else -1
                physical({**self.data, name: wrong}, self.raw)

    def test_reject_changed_captures(self):
        for name, pos in (
            ("axis", (0, 0)),
            ("historyParts", (7, 1, 3)),
            ("calibrationParts", (29, 2, 6)),
            ("historyTokens", (4, 0)),
            ("tokens", (7, 1)),
            ("score", (4, np.flatnonzero(self.data["index"][:, 0] == 4)[0], 1)),
            ("score", (7, 27, 2)),
            ("score", (3, 10, 0)),
            ("calibrationScore", (0, 53, 1)),
            ("calibrationDelta", (1, 12, 1)),
            ("delta", (6, 28, 0)),
            ("delta", (0, 4, 0)),
        ):
            with self.subTest(name=name, pos=pos), self.assertRaises(ValueError):
                wrong = self.raw[name].copy()
                wrong[pos] += 1
                physical(self.data, {**self.raw, name: wrong})

    def test_reject_reversed_step_with_correct_magnitude(self):
        for name in ("calibrationProjection", "projection"):
            for stage in range(1, len(self.raw[name])):
                with (
                    self.subTest(name=name, stage=stage),
                    self.assertRaises(ValueError),
                ):
                    wrong = self.raw[name].copy()
                    wrong[stage] *= -1
                    physical(self.data, {**self.raw, name: wrong})

    def test_degenerate(self):
        for name in (
            "historyState",
            "calibrationState",
            "parts",
            "state",
            "historyParts",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                physical(self.data, {**self.raw, name: np.zeros_like(self.raw[name])})
        with self.assertRaises(ValueError):
            physical(self.data, {**self.raw, "parts": self.raw["parts"].astype(float)})
