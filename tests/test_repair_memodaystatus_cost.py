"""Toy post-encoding timings with shuffled joint carrier and warehouse states."""

import unittest

import numpy as np
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodaystatus_cost import recount, summarize


def _inputs():
    rng = np.random.default_rng(865704)
    order = rng.permutation(np.tile(np.arange(128), 2))
    plan = schedule(rng, 128)
    target = rng.integers(8, size=(256, 32, 4))
    pred = np.broadcast_to(target, (13, 256, 32, 4)).copy()
    for arm, n in ((7, 64), (1, 128), (12, 256)):
        pred[arm, :n] = (target[:n] + 1) % 8
    timed = np.empty((128, 4, 8), dtype=np.int64)
    for i in range(256):
        a, s = divmod(order[i], 4)
        for arm, k in enumerate((0, 7, 1, 12)):
            timed[i // 8 :: 32, arm, i % 8] = pred[k, i, a, s]
    time = np.zeros((128, 4, 4))
    time[:, :, 0] = np.arange(1, 129)[:, None] * np.arange(1, 5)
    time[:, :, 1] = np.arange(1, 5) * 8
    time[:, :, 2] = np.arange(128)[:, None] * 2**20
    time[:, :, 3] = (np.arange(4) + 128) * 2**20
    return (
        {"order": order, "plan": plan, "timedPred": timed, "time": time},
        pred,
        target,
    )


class TestStatusCost(unittest.TestCase):
    def _both(self, *args):
        out = summarize(*args)
        check = recount(*args)
        self.assertEqual(check.keys(), out.keys())
        for k, x in out.items():
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_allclose(x, check[k], rtol=1e-12, atol=1e-10, err_msg=k)
        return out

    def test_totals_units_and_zero_correct(self):
        out = self._both(*_inputs())
        self.assertTrue(out["valid"])
        self.assertEqual(out["valid"].shape, ())
        np.testing.assert_array_equal(out["hits"], [256, 192, 128, 0])
        np.testing.assert_array_equal(out["mismatch"], 0)
        factors = np.arange(1, 5)
        passes = 32 * np.outer([16.5, 48.5, 80.5, 112.5], factors)
        np.testing.assert_array_equal(out["passMs"], passes)
        np.testing.assert_array_equal(out["wallMs"], 32 * 64.5 * factors)
        np.testing.assert_allclose(out["batchMs"], np.outer(factors, [64.5, 121.65]))
        np.testing.assert_array_equal(out["cpuMs"], factors)
        np.testing.assert_array_equal(out["peakMiB"], np.arange(128, 132))
        np.testing.assert_array_equal(out["incrementMiB"], 127)
        np.testing.assert_allclose(
            out["correctPerSecond"],
            np.array([256, 192, 128, 0]) * 1000 / (32 * 64.5 * factors),
        )

    def test_detect_drift_in_any_pass(self):
        raw, pred, target = _inputs()
        raw["timedPred"][[0, 33, 67, 127], 2, 3] ^= 1
        raw["timedPred"][127, 0, 7] ^= 2
        out = self._both(raw, pred, target)
        self.assertFalse(out["valid"])
        np.testing.assert_array_equal(out["mismatch"], [1, 0, 4, 0])

    def test_reject_changed_plan_or_account_assignment(self):
        raw, pred, target = _inputs()
        for key in ("order", "plan"):
            changed = {**raw, key: np.roll(raw[key], 1, axis=-1)}
            for fn in (summarize, recount):
                with self.assertRaises(ValueError):
                    fn(changed, pred, target)

    def test_reject_impossible_measurements(self):
        raw, pred, target = _inputs()
        for k, value in ((0, 0), (1, np.nan), (1, -1), (2, 1.1), (3, 0), (3, np.inf)):
            bad = raw["time"].copy()
            bad[1, 3, k] = value
            for fn in (summarize, recount):
                with self.assertRaises(ValueError):
                    fn({**raw, "time": bad}, pred, target)

    def test_reject_bad_days(self):
        raw, p, y = _inputs()
        for pred, target in (
            (p[:-1], y),
            (p, y + 8),
            (p, y.astype(np.int32)),
            (p, y[:, :, 0]),
        ):
            for fn in (summarize, recount):
                with self.assertRaises(ValueError):
                    fn(raw, pred, target)
