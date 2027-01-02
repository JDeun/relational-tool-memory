"""Check train-only language offsets against independent synthetic margins."""

import unittest

import numpy as np
from rtm_repair_memodayanswercenter_policy import center
from rtm_repair_memodayanswercenter_qwen import read
from rtm_repair_memodaytwinnative_policy import decode

eq = np.testing.assert_array_equal


class AnswerCenter(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9479)
        tokens = np.array([23, 11])
        # Two question slots, each English then Korean, with four pairs each.
        self.offset = np.tile(np.repeat([2, -3], 4), 2)
        margin = (
            self.offset
            + np.arange(-3, 5).repeat(2)[:, None, None]
            - 0.5
            + np.array([-2, 2])[:, None]
            + np.tile([-1, 0, 3, -2], 4)
        )
        no = rng.integers(-6, 7, (16, 2, 16))
        self.train = {
            "logits": np.stack((no + margin, no), axis=-1).astype(np.float32),
            "tokens": tokens,
        }
        logits = rng.integers(-4, 5, (16, 9, 3, 2, 16, 2)).astype(np.float32)
        logits[:, :, 2] = logits[:, :1, 2]
        self.raw = {"logits": logits, "tokens": tokens.copy()}
        self.weights = {}
        for key in ("x", "z"):
            self.raw[key] = rng.normal(size=(2, 64, 4, 3)).astype(np.float32)
            for part in ("loc", "sd", "w", "bias"):
                value = rng.normal(size=(2,) if part == "bias" else (2, 3))
                self.weights[f"avg{key.upper()}_{part}"] = (
                    abs(value) + 1 if part == "sd" else value
                )

    def test_offsets_ignore_held_out_logits_and_preserve_inputs(self):
        train_before = self.train["logits"].copy()
        before = {k: a.copy() for k, a in self.raw.items()}
        bias, scores = center(self.train, self.raw, self.weights)
        eq(bias, [2, -3])
        moved = self.raw["logits"].copy()
        moved[..., 0] += 100
        other, changed = center(self.train, self.raw | {"logits": moved}, self.weights)
        eq(other, bias)
        eq(changed[0], scores[0] + 100)
        eq(scores[6:8], decode(self.raw, self.weights)[6:8])
        eq(changed[6:8], scores[6:8])
        eq(self.train["logits"], train_before)
        for key, value in before.items():
            eq(self.raw[key], value)

    def test_center_each_endpoint_before_probability_mixture(self):
        _, out = center(self.train, self.raw, self.weights)
        logits = self.raw["logits"].astype(float)
        margin = logits[..., 0] - logits[..., 1] - self.offset
        for arm in (0, 1):
            eq(out[arm], margin[:, :, arm].mean(2).swapaxes(0, 1))
        eq(out[8], out[0, ::-1])
        eq(out[9], out[0])
        left, right = margin[:, 0, 2].transpose(1, 0, 2)
        # Binary probability contrast from separately centered logit pairs.
        a, b = (1 / (1 + np.exp(-x)) for x in (left, right))
        for tick in range(9):
            p = tick / 8
            eq(out[2, tick], (left + right) / 2)
            eq(out[3, tick], p * left + (1 - p) * right)
            expected = 2 * (p * a + (1 - p) * b) - 1
            np.testing.assert_allclose(out[4, tick], expected, rtol=0, atol=1e-14)
            hard = (left + right) / 2 if tick == 4 else (left if tick > 4 else right)
            eq(out[5, tick], hard)
        self.assertFalse(np.allclose(out[4, 3], np.tanh(out[3, 3] / 2)))

    def test_exchanging_yes_and_no_reverses_only_native_margins(self):
        def swap(data):
            return data | {"logits": data["logits"][..., ::-1]}

        bias, out = center(self.train, self.raw, self.weights)
        reversed_bias, result = center(swap(self.train), swap(self.raw), self.weights)
        eq(reversed_bias, -bias)
        native = [0, 1, 2, 3, 4, 5, 8, 9]
        eq(result[native], -out[native])
        eq(result[6:8], out[6:8])

    def test_unmatched_token_ids_and_incomplete_training_panel_are_rejected(self):
        for ids in ([11, 23], [23, 99], [23]):
            with self.assertRaises(ValueError):
                center(self.train, self.raw | {"tokens": np.array(ids)}, self.weights)
        short = self.train | {"logits": self.train["logits"][:-1]}
        with self.assertRaises(ValueError):
            center(short, self.raw, self.weights)


class SavedAnswerCenter(unittest.TestCase):
    def test_saved(self):
        self.assertTrue(read(9481)["reproduced"])
