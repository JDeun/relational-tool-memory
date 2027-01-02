import unittest

import numpy as np
from rtm_carry_online_budget_confirmation_source_service_center import predict

PRIOR = np.array([0.25, 0.5, 0.25])


def sample(n):
    rng = np.random.default_rng(51)
    return {
        "start": 10 * np.arange(n),
        "duration": np.ones(n, dtype=int),
        "ids": np.arange(n) + 100,
        "pr": np.zeros(n, dtype=bool),
        "y": np.arange(n) % 3,
        "probs": rng.dirichlet(np.ones(3), size=(n, 2, 3, 16)),
    }


class Center(unittest.TestCase):
    def test_sliding_window_and_geometric_ratio_reference(self):
        v = sample(42)
        result = predict(v, PRIOR)
        self.assertEqual(result["history"].shape, (42, 32))
        self.assertEqual(result["early"].dtype, np.bool_)
        self.assertEqual(result["adjusted"].shape, v["probs"].shape)
        np.testing.assert_array_equal(result["history"][0], -1)
        np.testing.assert_array_equal(result["history"][3, :4], [2, 1, 0, -1])
        np.testing.assert_array_equal(result["baseline"][0], PRIOR)
        np.testing.assert_array_equal(result["residual"][:4], 0)
        self.assertTrue(np.any(result["residual"][4]))
        np.testing.assert_array_equal(result["history"][41], np.arange(40, 8, -1))
        for i in (3, 4, 41):
            past = slice(max(0, i - 32), i)
            counts = np.bincount(v["y"][past], minlength=3)
            base = (counts + 4 * PRIOR) / (counts.sum() + 4)
            np.testing.assert_allclose(result["baseline"][i], base)
            expected = np.broadcast_to(base, v["probs"][i].shape).copy()
            if i >= 4:
                ratio = v["probs"][i] / np.prod(v["probs"][past], axis=0) ** (
                    1 / counts.sum()
                )
                expected *= ratio**0.25
                expected /= expected.sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(
                result["adjusted"][i], expected, rtol=0, atol=1e-14
            )
        np.testing.assert_allclose(
            result["residual"].sum(axis=-1), 0, rtol=0, atol=1e-14
        )

    def test_no_access_to_unfinished_or_simultaneous_rows(self):
        v = sample(7)
        v["duration"][:4] = [40, 31, 19, 9]
        initial = predict(v, PRIOR)
        np.testing.assert_array_equal(initial["history"][4, :3], [3, 2, -1])
        np.testing.assert_array_equal(initial["history"][5, :6], [4, 1, 0, 3, 2, -1])
        unavailable = v["start"] + v["duration"] >= 40
        v["y"][unavailable] = (v["y"][unavailable] + 1) % 3
        changed = predict(v, PRIOR)
        np.testing.assert_array_equal(initial["adjusted"][:5], changed["adjusted"][:5])
        self.assertFalse(np.array_equal(initial["baseline"][5], changed["baseline"][5]))

    def test_event_segments_only_reset_reporting(self):
        v = sample(70)
        v["pr"][32:68] = True
        v["duration"][:32] = 651 - v["start"][:32]
        output = predict(v, PRIOR)
        np.testing.assert_array_equal(
            np.flatnonzero(~output["early"]), [64, 65, 66, 67]
        )
        self.assertTrue((output["history"][66] < 32).any())
        self.assertEqual(output["history"][68, 0], 67)
        self.assertTrue(np.any(output["residual"][68]))
        v["pr"][:] = False
        other = predict(v, PRIOR)
        np.testing.assert_array_equal(other["adjusted"], output["adjusted"])
        self.assertFalse(other["early"][68])

    def test_order_by_time_and_id_not_input_row(self):
        v = sample(80)
        v["pr"][35:] = True
        v["start"][34] = v["start"][35]
        expected = predict(v, PRIOR)
        rng = np.random.default_rng(47)
        order = rng.permutation(80)
        actual = predict({k: a[order] for k, a in v.items()}, PRIOR)
        for key in ("early", "adjusted", "residual", "baseline"):
            np.testing.assert_array_equal(actual[key], expected[key][order])
        history = actual["history"]
        np.testing.assert_array_equal(
            np.where(history < 0, -1, order[history]), expected["history"][order]
        )

    def test_guard_against_bad_data(self):
        v = sample(6)
        for prior in ([0, 0, 1], [0.5, 0.6, 0.7], [1, 2]):
            with self.assertRaises(ValueError):
                predict(v, prior)
        for key, bad in (
            ("duration", -v["duration"]),
            ("ids", v["ids"] * 0),
            ("start", np.full(6, np.iinfo(np.int64).max)),
            ("y", v["y"] + 1),
            ("probs", v["probs"][:, :, :, :4]),
            ("probs", v["probs"] + np.nan),
            ("probs", v["probs"] * 0.5),
        ):
            with self.assertRaises(ValueError):
                predict({**v, key: bad}, PRIOR)
