"""Synthetic seed pairs checked against the R8045 and R8048 acceptance rules."""

import unittest

import numpy as np
from rtm_repair_memoquotaact_score import score
from rtm_repair_memoquotaseed_verify import verify
from rtm_repair_memoquotause_policy import design
from rtm_repair_memoquotause_score import evaluate
from test_repair_memoquotabatch_verify import inputs


def synthetic():
    random, _, _, d, baseline, _ = inputs()
    d["seeds"] = np.arange(807101, 807104)
    d["randomSteps"] = random["steps"]
    direct = baseline["direct"]
    pred = np.zeros((3, 2, 2, 64, 10, 2), int)
    pred[..., 1] = 1
    pred[..., 0, :] = direct[:, 0]
    # A full case in either obvious mode has mass 4/256. For seed 3, lose
    # three instead of four such cases, so the gain falls just short.
    pred[:2, 0, :, [0, 4, 16, 20], 0] = (0, 1)
    pred[2, 0, :, [0, 4, 8], 0] = (0, 1)
    pred[..., 8, :] = pred[..., 0, :]
    pred[..., 7, :] = pred[..., np.arange(64) ^ 4, 0, :]
    # One model meets the gain threshold twice, but ties noPast in the
    # second grouped trial. The third trial also fails restoration.
    pred[1, 1, 1, :, 5] = direct[:, 0]
    pred[2, 1, 1, 1, 8] = (0, 1)
    y = {"pred": pred, "direct": direct}

    z = {}
    grid = design(d)
    for s, b in np.ndindex(3, 2):
        single = {"pred": pred[s, b], "direct": direct}
        metrics = score(d, single)
        use = evaluate(grid, single)
        for name, value in (
            ("accuracy", metrics["summary"][..., 1]),
            ("groups", use["counts"][:, 0]),
            ("restored", metrics["restored"]),
            ("pass", metrics["pass"] & use["pass"]),
            ("both", metrics["both"]),
            ("internal", metrics["internal"]),
        ):
            if name not in z:
                z[name] = np.empty((3, 2, *value.shape), dtype=value.dtype)
            z[name][s, b] = value
    z["flips"] = np.zeros((3, 2, 2, 2), int)
    z["flips"][..., 1] = 32
    z["flips"][2, 0, :, 0] = 2
    z["gain"] = np.array([[16, 16], [16, 16], [12, 12]]) / 256
    z["improve"] = np.array([[True, True], [True, False], [False, False]])
    z["stable"] = np.array([True, False])
    return d, y, z


class TestSeedReplay(unittest.TestCase):
    def test_gates_and_consistency(self):
        d, y, z = synthetic()
        result = verify(d, y, z)
        self.assertTrue(result["both"][0, 0, 0])
        self.assertFalse(result["pass"][0, 0, 0])
        self.assertFalse(result["restored"][2, 1, 1])
        np.testing.assert_array_equal(result["stable"], [True, False])

    def test_refuse_alias_or_opposite_history_mismatch(self):
        for row, arm, message in (
            (3, 9, "indistinguishable"),
            (0, 7, "flipped history"),
        ):
            d, y, z = synthetic()
            y["pred"][2, 1, 0, row, arm] = (0, 2)
            with self.subTest(arm=arm), self.assertRaisesRegex(AssertionError, message):
                verify(d, y, z)

    def test_seeds_schedule_and_metrics(self):
        d, y, z = synthetic()
        with self.assertRaises(ValueError):
            verify({**d, "seeds": np.ones(3, int)}, y, z)
        with self.assertRaises(AssertionError):
            verify({**d, "randomSteps": d["randomSteps"][::-1]}, y, z)
        for key in ("groups", "accuracy", "flips", "gain", "stable"):
            bad = z[key].copy()
            bad.flat[0] = 0 if bad.flat[0] else 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(d, y, {**z, key: bad})


if __name__ == "__main__":
    unittest.main()
