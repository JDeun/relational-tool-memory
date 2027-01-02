import unittest

import numpy as np
import rtm_repair_memodaycausesplit_decisions as reference
import rtm_repair_memodaycausesplit_score as second
from rtm_repair_memodaycausewrite_decisions import contexts, masks, paths
from rtm_repair_memodaycausewrite_policy import assemble
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodaycausewrite_score import evaluate, outcomes
from rtm_repair_memodaycausewrite_verify import controls


class Paired(unittest.TestCase):
    def test_cases(self):
        rng = np.random.default_rng(9625)
        raw = {
            "pred": rng.normal(size=(3, 10, 3, 16, 16)).astype(np.float32),
            "legacy": rng.normal(size=(6, 3, 16, 16)).astype(np.float32),
        }
        scores = assemble(raw)
        np.testing.assert_array_equal(scores, paths(raw))
        n = 5
        data = {
            k: np.tile(
                rng.integers(3, size=(n, 2, 2, 2, 32), dtype=np.uint8), (1, 1, 1, 2, 1)
            )
            for k in ("ticks", "cause", "prior")
        }
        data["scores"] = np.stack([scores] * 2)
        truth = rng.choice([-1, 1], size=(n, 2, 32))
        labels = rng.integers(2, size=(16, 16, 2)).astype(bool)
        a, b, c = outcomes(data, truth, labels)
        self.assertTrue(c)
        for u, v in zip(
            (a, b),
            contexts(
                data["scores"],
                data["ticks"],
                data["cause"],
                data["prior"],
                truth,
                labels,
            ),
            strict=True,
        ):
            np.testing.assert_array_equal(u, v)
        report = evaluate(a, b, c)
        for key, value in masks(report["gain"], report["ci"], c).items():
            np.testing.assert_array_equal(report[key], value)
        prob = rng.random((2, 16, 16))
        split = second.evaluate(a, b, c, prob, labels)
        np.testing.assert_array_equal(
            split["accuracy"], reference.accuracy(prob, labels)
        )
        for key, value in reference.masks(split["gain"], split["ci"], c).items():
            np.testing.assert_array_equal(split[key], value)

    def test_hooks(self):
        empty = {"errors": np.zeros((16, 3, 3, 3)), "unbound": np.zeros((24, 3))}
        self.assertTrue(controls(empty))
        empty["errors"][3, 1, 2, 2] = 1e-8
        self.assertFalse(controls(empty))

    def test_posterior(self):
        rng = np.random.default_rng(9618)
        g = np.zeros((500, 32), np.int8)
        g[:, :4] = rng.integers(6, size=(500, 4))
        np.testing.assert_array_equal(classify(g), infer(g))
        with self.assertRaises(ValueError):
            classify(g + 1)
