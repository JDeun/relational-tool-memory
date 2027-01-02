"""R1378–80. No held provenance and the original schedule and gradient path."""

import unittest

import numpy as np
import rtm_trust_local_teacher as study
import torch


class TeacherChecks(unittest.TestCase):
    def test_identity(self):
        a = np.full((2, 64), 0.9)
        c = np.full((2, 64), 0.2)
        m = np.array([True, False])
        np.testing.assert_array_equal(study.teacher(a, c, m), np.stack([a[0], c[1]]))
        with self.assertRaises(AssertionError):
            study.teacher(a, c, m.astype(float))

    def test_replace(self):
        train = {"x": [[1, 2]], "odds": [0.1], "y": [0.0]}
        doc = {"train": train, "held": {"x": [[0, 3]], "odds": [1.0]}, "order": [[0]]}
        data = study.replace(doc, {"flags": [False], "y": [0.1]})
        self.assertIs(data["held"], doc["held"])
        self.assertEqual(data["train"], train | {"y": [0.1]})
        self.assertEqual(train["y"], [0.0])
        self.assertEqual(set(data), {"train", "held", "order"})

    def test_parity_on_hard_targets(self):
        x = torch.rand(16384, 8, generator=torch.Generator().manual_seed(137802))
        x[:, 1] = 0.0
        doc = {
            "train": {
                "x": x.tolist(),
                "odds": [0.0] * len(x),
                "y": [0.0, 1.0] * (len(x) // 2),
            },
            "order": np.tile(np.arange(len(x)), 2).reshape(-1, 128).tolist(),
        }

        def fn(x, w):
            return study.fit.direct("bilinear", x, w)

        a, l, _ = study.fit.fit(doc, fn)
        b, m, _ = study.learn(doc, fn)
        self.assertEqual(l, m)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        doc["train"]["y"][0] = 1.2
        with self.assertRaises(AssertionError):
            study.learn(doc, fn)
