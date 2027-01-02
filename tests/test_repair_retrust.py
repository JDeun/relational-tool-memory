"""Online prediction and acquisition checks using synthetic traces only."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_retrust_search as search
import rtm_repair_retrust_stream as stream


class RetrustSearchTest(unittest.TestCase):
    def test_one_update_and_decay_without_further_audits(self):
        grid = np.arange(1, 40, 2) / 40
        np.testing.assert_array_equal(search.GRID, grid)
        sel = np.array([[0, -1, -1, -1], [1, -1, -1, -1]])
        reply = np.array([[1, -1, -1, -1], [0, -1, -1, -1]])
        for a, b, d in search.CONFIG:
            with self.subTest(config=(a, b, d)):
                q = search.forecast(sel, reply, (a, b, d))
                weights = np.exp((a - 1) * np.log(grid) + (b - 1) * np.log1p(-grid))
                mean = np.average(grid, weights=weights)
                second = np.average(grid**2, weights=weights)
                post = (second / mean, (mean - second) / (1 - mean))
                expected = np.full((2, 4, 2), mean)
                for i in range(2):
                    expected[i, 1:, i] += (post[i] - mean) * (1 - 1 / d) ** np.arange(
                        1, 4
                    )
                np.testing.assert_allclose(q, expected, atol=1e-14, rtol=0)
                self.assertGreater(q[0, 1, 0], mean)
                self.assertLess(q[1, 1, 1], mean)

    def test_pre_observation_prediction_and_source_isolation(self):
        sel = np.tile(np.array([1, -1, 0, 1, 0, -1]), (2, 1, 9))
        bit = np.where(sel < 0, -1, sel)
        modified = bit.copy()
        modified[0, 0, 18:] = np.where(sel[0, 0, 18:] == 1, 0, bit[0, 0, 18:])
        for fn in (search.simple, lambda s, r: search.forecast(s, r, (0.5, 1.5, 96))):
            before, after = [
                fn(sel, r).reshape(-1, 2, 1, 54, 2) for r in (bit, modified)
            ]
            np.testing.assert_array_equal(before[..., :19, :], after[..., :19, :])
            np.testing.assert_array_equal(before[..., 0], after[..., 0])
            np.testing.assert_array_equal(before[:, 1], after[:, 1])
            self.assertTrue((before[:, 0, 0, 19, 1] > after[:, 0, 0, 19, 1]).all())
            # A paid reply at t affects t+1 even if no check is available there.
            self.assertTrue((before[:, 0, 0, 19, 1] > 0.5).all())

    def test_rolling_counts_use_paid_visits_per_source(self):
        sel = np.tile([0, 1, -1, -1], 21)
        bits = np.where(sel < 0, -1, 0)
        bits[::4][:3] = 1
        bits[1::4] = 1
        window, lifetime = search.simple(sel, bits)
        for i, j in np.ndindex(len(sel), 2):
            old = bits[:i][sel[:i] == j]
            for pred, history in ((lifetime, old), (window, old[-16:])):
                self.assertAlmostEqual(
                    pred[i, j], (1 + sum(history)) / (4 + len(history))
                )
        self.assertLess(window[-1, 0], lifetime[-1, 0])
        self.assertGreater(lifetime[-1, 1], 0.5)

    def test_paid_loss_uses_only_selected_forecasts_and_correct_signs(self):
        sel = np.array([[1, -1, 0], [0, 1, 0]])
        reply = np.array([[1, -1, 0], [1, 0, 0]])
        p = np.array(
            [[[0.2, 0.7], [0.4, 0.9], [0.8, 0.6]], [[0.9, 0.3], [0.4, 0.6], [0.1, 0.2]]]
        )
        expected = -np.log([0.7 * 0.2, 0.9 * 0.4 * 0.9]) / [2, 3]
        np.testing.assert_allclose(
            search.paid_loss(sel, reply, p), expected, rtol=0, atol=1e-14
        )
        paid = sel[..., None] == np.arange(2)
        np.testing.assert_allclose(
            search.paid_loss(sel, reply, np.where(paid, p, 0.01)),
            expected,
            rtol=0,
            atol=1e-14,
        )

    def test_invalid_traces_probabilities_and_config(self):
        s = np.array([0, -1, 1])
        for a, b in (
            (s, s[:-1]),
            (s.astype(float), s),
            (s, np.array([1, 1, 1])),
            (s, np.array([2, -1, 0])),
            (np.array([-2, -1, 0]), s),
            (s[:0], s[:0]),
            (np.array(0), np.array(0)),
        ):
            self.assertRaises(ValueError, search.simple, a, b)
            self.assertRaises(ValueError, search.forecast, a, b, search.CONFIG[0])
        self.assertRaises(ValueError, search.forecast, s, s, (1, 1, 100))
        p = np.full((3, 2), 0.5)
        absent = np.full_like(s, -1)
        self.assertRaises(ValueError, search.paid_loss, absent, absent, p)
        self.assertRaises(ValueError, search.paid_loss, s, s, p[:, 0])
        for invalid in (np.inf, np.nan, 0, 1, -0.2, 1.2):
            p[0, 0] = invalid
            self.assertRaises(ValueError, search.paid_loss, s, s, p)


class RetrustStreamTest(unittest.TestCase):
    def setUp(self):
        self.d = {"mass": np.full((2, 2), 0.5)}
        self.v = {
            "part": np.array([[0.4, -0.6], [-0.4, 0.6]]),
            "reverse": np.array([1, 0]),
        }

    def test_same_observations_budgets_and_substitution(self):
        with patch.object(stream, "SEED", 155), patch.object(stream, "PATHS", 4):
            rows = stream.simulate(self.d, self.v)
        self.assertEqual(stream.SCENARIOS, ("stable", "recovery", "exchange", "FRF"))
        for key in ("observed", "ticket", "selected"):
            val = rows[key]
            np.testing.assert_array_equal(val, np.broadcast_to(val[0], val.shape))
        ticket = rows["ticket"].reshape(4, 2, 4, 15, 48)
        np.testing.assert_array_equal(
            np.sort(ticket), np.broadcast_to(np.arange(48), ticket.shape)
        )
        sel, reply = rows["selected"], rows["reply"]
        self.assertEqual(sel.shape, (4, 2, 4, 720))
        self.assertTrue(np.isin(sel, [-1, 0, 1]).all())
        np.testing.assert_array_equal((sel >= 0).reshape(4, 2, 4, 360, 2).sum(-1), 1)
        np.testing.assert_array_equal(reply < 0, sel < 0)
        # Reproduce the independent fair two-item draws without using either
        # the simulator's event flags or its clean records as oracle inputs.
        rng = np.random.default_rng(155)
        shape = (2, 4, 720, 2)
        observed = (rng.random(shape) >= 0.5).astype(int)
        replacement = (rng.random(shape) >= 0.5).astype(int)
        rng.random((2, 4, 15, 48))
        noise = rng.random(shape)
        np.testing.assert_array_equal(rows["observed"][0], observed)
        for world in range(4):
            for path in range(4):
                for src in range(2):
                    focal = (path % 2) == src
                    steps = np.arange(720)
                    middle = (steps >= 240) & (steps < 480)
                    rate = (
                        0.02 if focal else 0.07,
                        np.where(middle, 0.91, 0.03) if focal else 0.08,
                        np.where((steps % 180 < 90) == focal, 0.86, 0.06),
                        0.88 if focal else 0.12,
                    )[world]
                    event = noise[:, path, :, src] < rate
                    obs = observed[:, path, :, src]
                    expected = obs ^ event
                    if world == 3:
                        replace = event & middle
                        expected[replace] = replacement[:, path, :, src][replace]
                        self.assertTrue(np.any(replace & (obs == expected)))
                        self.assertTrue(np.any(replace & (obs != expected)))
                    np.testing.assert_array_equal(
                        rows["clean"][world, :, path, :, src], expected
                    )
                    np.testing.assert_array_equal(
                        rows["damage"][world, :, path, :, src], expected != obs
                    )
                    paid = sel[world, :, path] == src
                    np.testing.assert_array_equal(
                        reply[world, :, path][paid], (expected != obs)[paid]
                    )

    def test_invalid_streams(self):
        self.assertRaises(
            ValueError, stream.simulate, {"mass": np.ones((1, 2))}, self.v
        )
        self.assertRaises(
            ValueError, stream.simulate, self.d, {**self.v, "part": np.zeros((2, 2))}
        )
        self.assertRaises(
            AssertionError, stream.simulate, self.d, {**self.v, "reverse": np.arange(2)}
        )
        self.assertRaises(
            AssertionError,
            stream.simulate,
            {"mass": np.array([[0.25, 0.75], [0.5, 0.5]])},
            self.v,
        )
