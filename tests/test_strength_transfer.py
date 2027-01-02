import unittest

import numpy as np
import rtm_carry_online_budget_strength_transfer as trial


class TestTransfer(unittest.TestCase):
    def test_only_relation(self):
        x = np.ones((3, 2, 8))
        x[:, 0, 4:7] = [[0, 0, 0], [0.25, 0.75, 0], [0, 1, 0]]
        original = x.copy()
        w = np.random.default_rng(3).normal(size=(5, 2, 8, 8))
        changed, s, err = trial.transform(x, w)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(changed[:, 0], x[:, 0])
        np.testing.assert_array_equal(s, [0, 0.5, 1])
        np.testing.assert_array_equal(changed[:, 1], x[:, 1] * s[:, None])
        self.assertLess(err, 1e-12)

    def test_check_all_channels_and_controls(self):
        old = np.random.default_rng(4).normal(size=(5, 3, 3, 4))
        old[:, 1] = 0
        probe = [2, 0]
        s = np.array([0.2, 0.3, 0.8])
        y = np.concatenate([old * s[None, None, :, None], old[:, :, probe]], axis=2)
        self.assertEqual(trial.compare(y, old, s, probe), [0, 0])
        for index in [(0, 1, 0, 0), (3, 2, 0, 3), (1, 0, 4, 2)]:
            bad = y.copy()
            bad[index] += 1e-7
            with self.assertRaises(AssertionError):
                trial.compare(bad, old, s, probe)

    def test_archived_calibration_and_rejection(self):
        root = trial.RESULT.parent

        def load(tag, lock):
            path = root / f"rtm-autoresearch-5320-{tag}.npz"
            self.assertEqual(trial.pred.sha(path), lock)
            with np.load(path) as z:
                return dict(z)

        src = "cd79ce80f0fb5f4904111bf97f039c3123267b0b9c15a100356ffd8516803828"
        small = load("control-input", src)
        calibrate = load(
            "strength-controls",
            "1b33dd9b67c07a85c09163f94bdef30deb8b60ebb493a33175bd966007675f4a",
        )
        rejected = load(
            "strength-rejected",
            "1d5367044ec021dc36306de0bdb3da88f64edd1b477b3fb71512654743e3403b",
        )
        self.assertEqual(
            trial.pred.sha(trial.RESULT),
            "420012abae83d2daf0c7ffdcc507059a6b82b3e66b43c6f39080a6a4b2728453",
        )
        _, meta = trial.verify()
        self.assertEqual(meta["probeError"], 0)
        data, s, probe, _ = trial.build()
        np.testing.assert_array_equal(small["x"], data["x"][-48:])
        for k in ("w", "weights"):
            np.testing.assert_array_equal(small[k], data[k])
        self.assertEqual(str(calibrate["input"]), src)
        self.assertEqual(str(rejected["input"]), trial.pred.sha(trial.INPUT))
        with np.load(trial.prior.RESULT) as old:
            np.testing.assert_array_equal(
                calibrate["scores"], old["scores"][:, :, probe]
            )
            for record in (calibrate, rejected):
                np.testing.assert_array_equal(record["weights"], old["weights"])
                np.testing.assert_array_equal(record["ordinary"], [6, 0])
                self.assertEqual(str(record["revision"]), str(old["revision"]))
            with self.assertRaises(AssertionError):
                trial.compare(rejected["scores"], old["scores"], s, probe)
