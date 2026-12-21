import unittest

import numpy as np
from rtm_repair_conduct_check import rebuild, reduce_rows
from rtm_repair_grounded_check import read


class Conduct(unittest.TestCase):
    def test_stages_with_no_answer_column(self):
        rng = np.random.default_rng(7309)
        slot = np.repeat(np.arange(16), 8)
        data = {
            "index": np.column_stack((slot // 2, slot % 2)),
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "order": rng.permuted(4 * slot[:, None] + np.arange(4), axis=1),
            "receipt": np.tile([1, 1, -1, -1], 16),
            "gram": np.tile(np.eye(4), (16, 4, 1, 1)),
            "cross": rng.uniform(-0.5, 0.5, (128, 4, 4)),
            "beta": rng.normal(size=20),
        }
        raw = {
            "hidden": rng.normal(size=(128, 2, 5, 11)).astype(np.float32),
            "reader": rng.normal(size=11),
            "logits": rng.normal(size=(23, 128, 2, 2)).astype(np.float32),
        }
        x = rebuild(data, raw)
        self.assertEqual(x.shape, (4, 128, 2, 6))
        m = raw["logits"].astype(float) @ np.array([1, -1])
        trace = read(data, raw["hidden"], raw["reader"])
        for i in range(4):
            for column, start in enumerate((5, 9, 13, 17), 1):
                np.testing.assert_array_equal(x[i, ..., column], m[start + i])
        np.testing.assert_array_equal(x[..., 0], -trace["mid"][13:17, ..., 0])
        np.testing.assert_array_equal(x[..., 5], trace["learned"][5:9].mean(-1))

    def test_conditional_and_ticket_denominators(self):
        x = np.zeros((4, 128, 2, 6))
        x[0, :, :, :5] = [[1, -0.5, 2, -2, -1], [-1, 0.5, 0, 0, 1]]
        x[1, :, :, :5] = [[0, 1, -1, -1, 1], [1, 0, 2, 3, 1]]
        w = np.repeat([[0.75], [0.25], [0], [0]], 128, axis=1)
        y = np.zeros(128, np.uint8)
        result = reduce_rows(x, y, w)
        np.testing.assert_allclose(
            result,
            [
                0.875,
                1,
                3 / 7,
                1 / 7,
                0.875,
                1.625,
                0.5,
                0.8125,
                0.9375,
                0.75,
                0.25,
                0.75,
                0.125,
                0.75,
                0.25,
            ],
            atol=1e-14,
            rtol=0,
        )
        reverse = reduce_rows(x, 1 - y, w)
        np.testing.assert_array_equal(reverse[:9], result[:9])
        np.testing.assert_array_equal(reverse[9:13], 1 - result[9:13])
        np.testing.assert_array_equal(reverse[13:], result[13:][::-1])

    def test_zero_support_and_ties(self):
        w = np.full((4, 128), 0.25)
        x = np.zeros((4, 128, 2, 6))
        x[:, :, 0] = 1e-12
        out = reduce_rows(x, np.arange(128) % 2, w)
        np.testing.assert_array_equal(out[:4], 0)
        np.testing.assert_array_equal(out[9:13], 0.5)
        np.testing.assert_array_equal(out[13:], 0)

    def test_invalid_weights_answers_and_nonfinite(self):
        w = np.full((4, 128), 0.25)
        x = np.zeros((4, 128, 2, 6))
        y = np.zeros(128)
        bad = w.copy()
        bad[:2, 0] = [-0.1, 0.6]
        for weight in (bad, w * 2, w[:, :-1]):
            with self.assertRaises(ValueError):
                reduce_rows(x, y, weight)
        with self.assertRaises(ValueError):
            reduce_rows(x, y + 2, w)
        x[0, 0, 0, 5] = np.nan
        with self.assertRaises(ValueError):
            reduce_rows(x, y, w)
