"""Synthetic tests for the R5693 continuation head and its NumPy replay."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_head as m
import torch
from torch import nn


class TestStopHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(73)
        cls.x = rng.normal(size=(39, 32))
        cls.train = np.arange(len(cls.x)) % 3 != 1
        cls.x[cls.train, 0] = 0.375
        cls.x[cls.train, 1] *= 1e-11
        cls.x[~cls.train, 3] += 15
        cls.y = rng.uniform(-0.02, 0.02, len(cls.x))
        cls.seed = 314159
        cls.fitted = m.fit(cls.x, cls.y, cls.train, cls.seed)

    def test_fitted_arrays_training_statistics_and_replay(self):
        shapes = {
            "center": (32,),
            "scale": (32,),
            "w1": (32, 32),
            "b1": (32,),
            "w2": (1, 32),
            "b2": (1,),
            "history": (400,),
            "prediction": (len(self.x),),
        }
        result = self.fitted
        self.assertEqual(set(result), set(shapes))
        for key, shape in shapes.items():
            self.assertEqual(result[key].shape, shape)
            self.assertEqual(result[key].dtype, np.float64)
            self.assertTrue(np.isfinite(result[key]).all())
        sample = self.x[self.train]
        np.testing.assert_array_equal(result["center"], sample.mean(0))
        np.testing.assert_array_equal(result["scale"], np.maximum(sample.std(0), 1e-8))
        np.testing.assert_array_equal(result["scale"][:2], 1e-8)
        for rows in (self.train, ~self.train):
            score = m.predict(result, self.x[rows])
            np.testing.assert_allclose(
                score, result["prediction"][rows], atol=1e-12, rtol=0
            )
            np.testing.assert_array_equal(score > 0, result["prediction"][rows] > 0)

    def test_initial_score_target_transform_and_raw_output(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            first = nn.Linear(32, 32, dtype=torch.float64)
            last = nn.Linear(32, 1, dtype=torch.float64)
        sample = self.x[self.train]
        scaled = (sample - sample.mean(0)) / np.maximum(sample.std(0), 1e-8)
        with torch.no_grad():
            initial = last(torch.tanh(first(torch.from_numpy(scaled))))[:, 0].numpy()
        goal = np.arcsinh(self.y[self.train] / 0.001)
        self.assertAlmostEqual(
            self.fitted["history"][0], np.mean((initial - goal) ** 2), places=12
        )
        self.assertGreater(self.fitted["prediction"].max(), 1)
        self.assertLess(self.fitted["prediction"].min(), -1)

    def test_heldout_labels_rng_and_reproducibility(self):
        changed = self.y.copy()
        changed[~self.train] = np.nan
        state = torch.random.get_rng_state()
        with torch.inference_mode():
            repeated = m.fit(self.x, changed, self.train, np.int64(self.seed))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for k in self.fitted:
            np.testing.assert_array_equal(repeated[k], self.fitted[k])
        other = m.fit(self.x, self.y, self.train, self.seed + 1)
        self.assertFalse(np.array_equal(other["w1"], self.fitted["w1"]))
        self.assertNotEqual(other["history"][0], self.fitted["history"][0])

    def test_heldout_features_do_not_change_weights(self):
        x = self.x.copy()
        x[~self.train] = -x[~self.train] * 7
        result = m.fit(x, self.y, self.train, self.seed)
        for k in self.fitted:
            if k != "prediction":
                np.testing.assert_array_equal(result[k], self.fitted[k])
        self.assertFalse(
            np.array_equal(result["prediction"], self.fitted["prediction"])
        )

    def test_predict_linear_scale_and_bias(self):
        fixed = dict(self.fitted)
        fixed["w2"] = np.zeros((1, 32))
        fixed["b2"] = np.array([-2.5])
        np.testing.assert_array_equal(m.predict(fixed, self.x), -2.5)
        fixed["b2"] = np.array([0.0])
        self.assertFalse((m.predict(fixed, self.x) > 0).any())

    def test_input_and_parameter_errors(self):
        args = [self.x, self.y, self.train, self.seed]
        for i, value in (
            (0, self.x[:, :31]),
            (0, self.x * np.nan),
            (1, self.y[:-1]),
            (1, self.y * np.inf),
            (2, ~np.ones_like(self.train)),
            (2, self.train[:-1]),
            (2, self.train.astype(int)),
            (3, True),
            (3, 0.1),
            (3, 2**64),
        ):
            with self.assertRaises(ValueError):
                m.fit(*args[:i], value, *args[i + 1 :])
        for key, value in (
            ("scale", np.zeros(32)),
            ("center", np.zeros(33)),
            ("w1", np.eye(32) * np.nan),
            ("b1", np.ones((1, 32))),
            ("w2", np.ones(32)),
            ("b2", np.array([np.inf])),
        ):
            with self.assertRaises(ValueError):
                m.predict({**self.fitted, key: value}, self.x)


if __name__ == "__main__":
    unittest.main()
