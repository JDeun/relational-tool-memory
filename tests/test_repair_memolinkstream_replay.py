"""Synthetic checks for causal replay, resets and damaged stream records."""

import unittest

import numpy as np
from rtm_repair_memolinkstream_filter import infer
from rtm_repair_memolinkstream_replay import replay


def fixture():
    rng = np.random.default_rng(309)
    prob = rng.dirichlet(np.ones(4), size=8192)
    rows = np.arange(8192)
    count = rng.integers(9, size=8192)
    count[::256] = 0
    worlds = rows % 32
    worlds[::256] = 7
    bits = (worlds[:, None] >> np.arange(4, -1, -1)) & 1
    result = infer(prob, count, lambda step, q: np.take_along_axis(bits, q, axis=1))
    return prob, count, result


class TestStreamReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob, cls.count, cls.h = fixture()

    def test_pre_case_prediction_and_resets(self):
        h = self.h
        current, future, novel = replay(self.prob, self.count, h)
        np.testing.assert_array_equal(current, h["current"])
        np.testing.assert_array_equal(future, h["future"])
        np.testing.assert_array_equal(novel, h["novel"])
        # Every stream starts with count zero and the solo answers 11.
        # The event is diagnostic but cannot change that same case's prior.
        np.testing.assert_allclose(h["risk"][::256, :2], 0.5, atol=1e-14, rtol=0)
        np.testing.assert_allclose(h["loss"][::256, :2], np.log(5), atol=1e-14, rtol=0)
        self.assertTrue(novel[::256].all())
        persistent = (7**8 + 7) / (8 * (7**8 + 1))
        hypotheses = np.array([0.25, 0.5, 0.75])
        likelihood = (persistent + (1 - 2 * persistent) * hypotheses) * 0.4
        mean = (likelihood @ hypotheses) / likelihood.sum()
        np.testing.assert_allclose(h["risk"][1::256, 1], mean, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            h["risk"][1::256, 0], (63 * mean + 0.5) / 64, rtol=0, atol=1e-14
        )
        self.assertTrue(np.isin(h["probe"][:, :, 2], [0, 1, 4]).all())

    def test_detect_falsified_fields(self):
        for name, loc in (
            ("risk", (256, 0)),
            ("loss", (255, 1)),
            ("probe", (512, 2, 2)),
            ("current", (8, 2)),
            ("future", (13, 3, 1)),
            ("novel", (100, 4)),
        ):
            x = self.h[name].copy()
            x[loc] = 0 if x[loc] else 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(self.prob, self.count, {**self.h, name: x})
        for name in ("prior", "posterior"):
            x = self.h[name].copy()
            x[10, 0] = 1 / 8
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(self.prob, self.count, {**self.h, name: x})

    def test_same_probe_must_receive_same_answer(self):
        for step in (0, 1, 2):
            answer = self.h["answer"].copy()
            # At the first case, equal initial risk ensures equal choices.
            answer[0, 1, step] ^= 1
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "answers"):
                replay(self.prob, self.count, {**self.h, "answer": answer})

    def test_reject_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "count"):
            replay(self.prob, self.count + 9, self.h)
        with self.assertRaisesRegex(ValueError, "prob"):
            replay(self.prob * 0.5, self.count, self.h)
        loss = self.h["loss"].copy()
        loss[-1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "loss"):
            replay(self.prob, self.count, {**self.h, "loss": loss})
