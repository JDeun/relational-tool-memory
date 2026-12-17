"""R1111–14. Prevent future or self conditioning and mixing input regimes."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_state_checks as dense
import rtm_timing_forecast as trial

source = trial.source


class TimingChecks(unittest.TestCase):
    def test_crossfit(self):
        rng = np.random.default_rng(1111)
        log = rng.normal(size=(128, 9))
        for i in range(4):
            altered = log.copy()
            altered[32 * i : 32 * i + 32, 3] += 30
            self.assertEqual(source.fit(log, i), source.fit(altered, i))
            self.assertNotEqual(source.fit(log, None), source.fit(altered, None))

    def test_online(self):
        *_, row, _ = dense.inputs(7, 64)
        log = np.random.default_rng(1112).normal(size=(128, 9))
        onset = source.prior.hazards(np.array([source.fit(log, None)]))
        a, c = source.replay(row, onset)
        other = [v.copy() for v in row]
        other[3][31:] = other[3][31:, :, ::-1]
        prev, after = source.replay(other, onset)
        np.testing.assert_array_equal(prev[:, :32], a[:, :32])
        np.testing.assert_array_equal(after[:, :31], c[:, :31])
        self.assertGreater(abs(after[:, 31] - c[:, 31]).max(), 1e-5)

    def test_run(self):
        train = trial.engine.train
        data = {
            "run": 1111,
            "sets": [{}] * 4 + [{"version": 827, "x": [], "before": []}],
        }
        with patch.object(train.write.projection, "digest", return_value=train.TIMED):
            self.assertEqual(train.validate_inputs(data), (1114, train.TIMED))
            data["sets"][-1]["y"] = []
            with self.assertRaises(AssertionError):
                train.validate_inputs(data)
        with self.assertRaises(AssertionError):
            trial.engine.validate({"run": 993}, "test", "test", run=1114)
        with self.assertRaises(AssertionError):
            trial.engine.validate(
                {"run": 1114, "inputs": train.ALIGNED}, "test", "test", run=1114
            )
