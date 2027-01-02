import unittest

import numpy as np
from rtm_repair_memodaypairedhint_policy import policy


class QuestionMemory(unittest.TestCase):
    def setUp(self):
        self.obs = {}
        for prefix in ("", "mid"):
            for key, val in (("coef", 1.0), ("mean", 0.0), ("scale", 1.0)):
                self.obs["a_" + prefix + (key.title() if prefix else key)] = np.full(
                    (2, 1), val
                )
        shape = (7, 64, 4)
        h = np.tile(np.array([2.0, -1.0], dtype=np.float32)[None, :, None], (64, 1, 1))
        h[1] = h[1, ::-1].copy()
        enabled = np.arange(64) != 1
        self.ep = {
            "choice": np.zeros(64),
            "weight": np.full(64, 0.8),
            "order": np.tile(np.arange(7), (8, 1)),
        }
        score = np.ones(shape)
        score[1, enabled] -= 0.25
        self.raw = {
            "mid": h,
            "final": h.copy(),
            "late": h.mean(1)[:, 0],
            "gate": enabled,
            "vector": h.mean(1) * enabled[:, None],
            "order": self.ep["order"],
            "score": score,
            "pred": np.ones(shape, dtype=int),
            "tokens": np.ones(shape, dtype=int),
            "probability": np.full(shape, 0.2),
            "early": np.zeros(shape, dtype=int),
            "diagnostic": np.ones((3, 64)),
        }
        self.args = (
            self.obs,
            "a",
            self.ep,
            self.raw["pred"][[0, 6]],
            self.raw["early"][6],
        )

    def test_intervention(self):
        self.raw["diagnostic"][0, 0] = -1
        np.testing.assert_array_equal(
            policy(self.raw, *self.args)["changes"], [1, 0, 0]
        )
        for step, i in ((0, 1), (1, 0), (2, 0)):
            with self.subTest(step=step), self.assertRaises(ValueError):
                copy = self.raw["diagnostic"].copy()
                copy[step, i] = -1
                policy(self.raw | {"diagnostic": copy}, *self.args)

    def test_memory_provenance(self):
        for key in (
            "mid",
            "vector",
            "late",
            "final",
            "probability",
            "score",
            "tokens",
            "pred",
            "early",
        ):
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                copy = self.raw[key].copy()
                copy.flat[0] += 1
                policy(self.raw | {key: copy}, *self.args)
        self.raw["gate"][1] = True
        with self.assertRaises(AssertionError):
            policy(self.raw, *self.args)
