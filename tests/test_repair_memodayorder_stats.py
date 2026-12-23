"""Check canonical scoring against queues induced by three actual visit orders."""

import unittest

import numpy as np
import rtm_repair_memodayorder_stats as stats
from rtm_repair_memodayorder_plan import plan


def fixture():
    visits = plan()
    arrival = visits[..., 0]
    truth = (np.array([0, 1, 4, 1])[:, None] + np.arange(256) // 8) % 8
    reference = np.stack([truth] * 6)
    reference[2] ^= 1
    pred = np.empty((6, 3, 128, 8), dtype=np.int64)
    for trace, sequence in enumerate(visits):
        for batch, (phase, block) in enumerate(sequence):
            pred[:, trace, batch] = reference[:, phase, 8 * block : 8 * (block + 1)]
            if phase == 3 and block == 23:
                pred[1, trace, batch, :3] ^= 1
    raw = {
        "pred": pred,
        "wallMs": np.stack([np.where(arrival == 0, 200.0, 50.0)] * 6),
        "cpuMs": np.stack([8.0 * (arrival + 1)] * 6),
        "energyJ": np.full((6, 3), 2048.0),
    }
    raw["energyJ"][5] = -1.0
    return raw, reference, truth, visits


class OrderStatsTest(unittest.TestCase):
    def test_same_phase_costs_but_different_queue_latency(self):
        for fn in (stats.summarize, stats.recount):
            out = fn(*fixture())
            np.testing.assert_array_equal(
                out["passHits"][1], [[256, 256, 256, 253]] * 3
            )
            np.testing.assert_array_equal(out["hits"][1], 1021)
            np.testing.assert_array_equal(out["restored"][1], 253)
            np.testing.assert_array_equal(out["restored"][0], 256)
            np.testing.assert_array_equal(out["mismatch"][1], [[0, 0, 0, 3]] * 3)
            np.testing.assert_array_equal(out["mismatch"][2], 0)
            np.testing.assert_array_equal(
                out["passWallMs"][0], [[6400, 1600, 1600, 1600]] * 3
            )
            np.testing.assert_array_equal(
                out["passCpuMs"][0], [[256, 512, 768, 1024]] * 3
            )
            np.testing.assert_array_equal(out["wallMs"], 11200)
            np.testing.assert_array_equal(out["cpuMs"], 2.5)
            np.testing.assert_array_equal(out["batchMs"][0], [[50, 200, 200]] * 3)
            np.testing.assert_array_equal(out["queueMs"][0, 1], [125, 200, 200])
            # The initial 200 ms visits overload a 100 ms queue in a long
            # uninterrupted run. Immediate revisits let it drain after each key.
            np.testing.assert_array_equal(
                out["passWithin500"][0],
                [[32, 0, 72, 256], [256, 256, 256, 256], [128, 32, 256, 256]],
            )
            np.testing.assert_array_equal(out["within500"][0], [360, 1024, 672])
            np.testing.assert_array_equal(out["within500"][2], 0)
            np.testing.assert_allclose(out["correctPerSecond"], out["hits"] / 11.2)
            np.testing.assert_array_equal(out["joulesPerCorrect"][[2, 5]], -1.0)
            np.testing.assert_array_equal(out["joulesPerCorrect"][0], 2.0)

    def test_exact_boundary_and_late_restoration(self):
        raw, reference, truth, visits = fixture()
        raw["wallMs"][0, 1] = 10.0
        raw["wallMs"][0, 1, :4] = [550, 50, 100.000001, 50]
        for fn in (stats.summarize, stats.recount):
            out = fn(raw, reference, truth, visits)
            np.testing.assert_array_equal(
                out["passWithin500"][0, 1], [248, 256, 248, 256]
            )

    def test_random_recount(self):
        raw, reference, truth, visits = fixture()
        rng = np.random.default_rng(882)
        raw["wallMs"] = rng.uniform(0.2, 215.0, (6, 3, 128))
        raw["cpuMs"] = rng.uniform(1, 8, (6, 3, 128))
        raw["pred"] = rng.integers(8, size=(6, 3, 128, 8), dtype=np.int64)
        result = stats.summarize(raw, reference, truth, visits)
        other = stats.recount(raw, reference, truth, visits)
        self.assertEqual(result.keys(), other.keys())
        for key, value in result.items():
            np.testing.assert_allclose(
                value, other[key], atol=1e-10, rtol=1e-12, err_msg=key
            )

    def test_reject_bad_schedule_or_measurement(self):
        raw, ref, truth, visits = fixture()
        early = visits.copy()
        early[1, [2, 3]] = early[1, [3, 2]]
        duplicate = visits.copy()
        duplicate[0, 1] = duplicate[0, 0]
        for fn in (stats.summarize, stats.recount):
            for bad in (visits[0], visits.astype(float), visits - 1, early, duplicate):
                with self.assertRaises(ValueError):
                    fn(raw, ref, truth, bad)
            for key, bad in (
                ("pred", raw["pred"] + 8),
                ("wallMs", raw["wallMs"] * 0),
                ("cpuMs", raw["cpuMs"][0]),
                ("energyJ", raw["energyJ"] + np.nan),
            ):
                with self.assertRaises(ValueError):
                    fn({**raw, key: bad}, ref, truth, visits)
