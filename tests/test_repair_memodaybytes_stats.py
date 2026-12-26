"""Synthetic byte-budget runs with known deadlines, reversals and energy gaps."""

import unittest

import numpy as np
import rtm_repair_memodaybytes_stats as stats


def fixture():
    truth = (np.arange(256) + np.array([0, 1, 5, 1])[:, None]) % 8
    reference = np.stack([truth] * 5)
    reference[1] ^= 1
    observed = np.repeat(reference[:, None], 2, axis=1)
    observed[0, 0, 0, -1] ^= 1
    observed[0, 1, 3, :3] ^= 1
    raw = {
        "pred": observed.reshape(5, 2, 128, 8),
        "wallMs": np.full((5, 2, 128), 50.0),
        "cpuMs": np.broadcast_to(np.repeat([8.0, 16, 24, 32], 32), (5, 2, 128)),
        "energyJ": np.full((5, 2), 2048.0),
    }
    raw["energyJ"][4] = -1.0
    return raw, reference, truth


class BytesTest(unittest.TestCase):
    def test_measured_costs_and_reference_parity(self):
        raw, expected, target = fixture()
        for fn in (stats.summarize, stats.recount):
            out = fn(raw, expected, target)
            for key in (
                "hits",
                "passHits",
                "mismatch",
                "restored",
                "within500",
                "passWithin500",
            ):
                self.assertEqual(out[key].dtype, np.int64)
            np.testing.assert_array_equal(out["hits"][0], [1023, 1021])
            np.testing.assert_array_equal(out["hits"][1], [0, 0])
            np.testing.assert_array_equal(out["restored"][0], [256, 253])
            np.testing.assert_array_equal(out["restored"][1:], 256)
            np.testing.assert_array_equal(out["mismatch"][1:], 0)
            np.testing.assert_array_equal(
                out["mismatch"][0], [[1, 0, 0, 0], [0, 0, 0, 3]]
            )
            np.testing.assert_array_equal(out["passHits"][0, 1], [256, 256, 256, 253])
            np.testing.assert_array_equal(out["within500"], out["hits"])
            np.testing.assert_array_equal(out["passWithin500"], out["passHits"])
            np.testing.assert_array_equal(out["wallMs"], 6400)
            np.testing.assert_array_equal(out["passWallMs"], 1600)
            np.testing.assert_array_equal(out["cpuMs"], 2.5)
            np.testing.assert_array_equal(out["passCpuMs"][0, 0], [256, 512, 768, 1024])
            np.testing.assert_array_equal(out["batchMs"], np.full((5, 2, 3), 50.0))
            np.testing.assert_array_equal(out["queueMs"], out["batchMs"])
            np.testing.assert_allclose(out["correctPerSecond"], out["hits"] / 6.4)
            np.testing.assert_array_equal(out["joulesPerCorrect"][[1, 4]], -1.0)
            np.testing.assert_array_equal(out["joulesPerCorrect"][2:4], 2.0)

    def test_deadline_across_pass_boundary_and_one_nanosecond_late(self):
        raw, expected, target = fixture()
        # Batch 31 takes 550 ms. Batch 32 finishes at exactly 500 ms including
        # its wait. Batch 33 misses by one nanosecond. The backlog then clears.
        raw["wallMs"][0, 0, 31:34] = [550, 50, 100.000001]
        raw["wallMs"][2, 0] = 200
        for fn in (stats.summarize, stats.recount):
            out = fn(raw, expected, target)
            np.testing.assert_array_equal(
                out["passWithin500"][0, 0], [248, 248, 256, 256]
            )
            self.assertEqual(out["within500"][0, 0], 1008)
            self.assertEqual(out["within500"][2, 0], 32)
            np.testing.assert_array_equal(out["batchMs"][2, 0], 200)
            np.testing.assert_allclose(out["queueMs"][2, 0], [6550, 12265, 12773])

    def test_random_recount(self):
        raw, expected, target = fixture()
        rng = np.random.default_rng(23)
        raw["wallMs"] = rng.uniform(0.2, 212, size=(5, 2, 128))
        raw["cpuMs"] = rng.random((5, 2, 128))
        raw["pred"] = rng.integers(8, size=(5, 2, 128, 8), dtype=np.int64)
        actual = stats.summarize(raw, expected, target)
        other = stats.recount(raw, expected, target)
        self.assertEqual(actual.keys(), other.keys())
        for name, values in actual.items():
            np.testing.assert_allclose(
                values, other[name], atol=1e-10, rtol=1e-12, err_msg=name
            )

    def test_invalid_inputs(self):
        raw, expected, target = fixture()
        for fn in (stats.summarize, stats.recount):
            for key, bad in (
                ("pred", raw["pred"][0]),
                ("pred", raw["pred"] + 8),
                ("wallMs", raw["wallMs"] * 0),
                ("wallMs", raw["wallMs"].astype(np.float32)),
                ("cpuMs", raw["cpuMs"] * -1),
                ("energyJ", raw["energyJ"] * 2),
                ("energyJ", raw["energyJ"] + np.nan),
            ):
                with self.assertRaises(ValueError):
                    fn({**raw, key: bad}, expected, target)
            with self.assertRaises(ValueError):
                fn(raw, expected[..., 1:], target)
            with self.assertRaises(ValueError):
                fn(raw, expected, target.astype(float))
