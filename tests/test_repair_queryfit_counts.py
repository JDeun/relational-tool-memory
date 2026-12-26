"""Tests for half-credit scoring, signed controls and correlated inspection paths."""

import unittest

import numpy as np
from rtm_repair_queryfit_counts import reduce_votes


class QueryfitCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7290)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        shape = (17, 4, 2, 2, 2, 16)
        self.paths = np.zeros((*shape, 8), np.int8)
        self.paths[..., 3] = 5
        self.raw = np.zeros((2, 21, 128, 245), np.int8)
        self.f = {
            "stages": self.paths,
            "raw": self.raw,
            "use": np.zeros(shape, bool),
            "calls": np.ones(shape, np.int8),
        }

    def score(self):
        return reduce_votes(self.index, self.f, self.mass)

    def test_all_interventions_and_direct_columns(self):
        self.paths[..., 9, :] = [9, 0, 1, 5, 13, 17, 9, 5]
        self.raw[0, 9, :, 0] = self.truth
        self.raw[0, 9, :, 1:82] = -self.truth[:, None]
        self.raw[0, 9, :, 82:163] = self.truth[:, None]
        self.raw[1, 9, :, 163:244] = -self.truth[:, None]
        self.raw[1, 9, :, 244] = self.truth
        self.raw[1, 17, :, 0] = self.truth
        self.raw[0, 13, :, 0] = -self.truth
        self.f["use"][..., 9] = True
        self.f["calls"][..., 9] = 2
        out = self.score()
        expected = np.full((8, 2, 252), 0.5)
        expected[4, 0, [0, 6]] = 0.75
        expected[4, 0, 4] = 0.25
        expected[4, 1, 5] = 0.75
        expected[4, 0, 8:89] = 0.25
        expected[4, 0, 89:170] = 0.75
        expected[4, 1, 170:251] = 0.25
        expected[4, 1, 251] = 0.75
        np.testing.assert_allclose(out["group"], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["effects"][0, 0], [1, 1 / 32, 0])
        np.testing.assert_allclose(out["use"], [15 / 16, 1 / 16])
        self.assertAlmostEqual(float(out["inspections"]), 49)
        self.assertEqual(out["clean"].shape, (2, 6, 245))
        np.testing.assert_array_equal(out["clean"][0, :, 0], [64, 64, 64, 128, 0, 64])
        np.testing.assert_array_equal(out["clean"][1, 3, 243:], [0, 128])

    def test_status_and_half_credit(self):
        for state, sign in enumerate((1, 1, 1, -1)):
            self.paths[:, state, ..., 3] = 5 + state
            self.paths[:, state, ..., 0] = 9 + state
            self.raw[0, 9 + state, :, 0] = sign * self.truth
            self.raw[1, 9 + state, :, 0] = -sign * self.truth
        self.raw[0, 6, :, 0] = -self.truth
        self.raw[1, 6, :, 0] = self.truth
        out = self.score()
        np.testing.assert_allclose(
            out["effects"],
            [
                [[0.7, 0.35, 0], [0.2, 0.05, 0.05], [0.1, 0.1, 0]],
                [[0.7, 0, 0.35], [0.2, 0.05, 0.05], [0.1, 0, 0.1]],
            ],
        )
        np.testing.assert_allclose(out["group"][:, 0, 0], 0.9)
        np.testing.assert_allclose(out["group"][:, 1, 0], 0.1)

    def test_repeat_and_probe_paths(self):
        self.mass[0] = np.eye(5, 17)
        # One possible path. A mixed probe pair with perfect repetition is impossible.
        for row, stage in [((0, 2, 1, 1, 1), 11), ((4, 2, 0, 1, 0), 10)]:
            self.paths[row][:, 0] = stage
            self.f["use"][row] = True
            self.f["calls"][row] = 0
            self.raw[:, stage, :, 0] = self.truth
        p = 0.2 * 0.1 * 0.5 * 0.04
        out = self.score()
        np.testing.assert_allclose(out["group"][..., 0], 0.5 + 0.5 * p)
        np.testing.assert_allclose(out["use"], [1 - p, p])
        self.assertAlmostEqual(float(out["inspections"]), 48 - 16 * p)

    def test_validation(self):
        for x, bad in (
            (self.index, 2),
            (self.paths, 21),
            (self.paths[..., 3], 9),
            (self.raw, 2),
            (self.mass, -1),
            (self.f["calls"], 3),
        ):
            old = x.flat[-1]
            x.flat[-1] = bad
            with self.assertRaises(ValueError):
                self.score()
            x.flat[-1] = old
