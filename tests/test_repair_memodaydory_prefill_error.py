"""Invented six-arm arrays with isolated perturbations and cancellation."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_prefill_error import analyze


def _fixture():
    return np.zeros((3, 6, 43, 8, 8), dtype=np.float64), np.zeros(
        (3, 6, 8), dtype=np.float64
    )


class PrefillErrorTest(unittest.TestCase):
    def test_order_scaling_first_failure_and_recovery(self):
        states, margins = _fixture()
        states[0, 2, 12, 0, 2] = -3
        states[0, 3, 12, 0, 2] = -2
        states[0, 3, 40, 4, 5] = 1e-3
        states[1, 3, 42, 7, 6] = 2.5e-5
        states[2, 3, 1, 7, 7] = 2e-5
        margins[2, 2, 1] = 3.0
        margins[2, 3, 1] = -1.0
        result = analyze(states, margins)
        json.dumps(result, allow_nan=False)
        self.assertEqual(
            set(result),
            {
                "3vs2",
                "2vs1",
                "1vs0",
                "3vs0",
                "5vs4",
                "0vs4",
                "1vs4",
                "2vs4",
                "3vs4",
                "telescoping",
            },
        )
        check = result["3vs2"]
        self.assertEqual(check["firstFailingLayer"], [12, 42, None])
        self.assertEqual(len(check["maxByLayer"]), 43)
        self.assertEqual(check["maxByLayer"][12], 0.25)
        self.assertEqual(check["maxByLayer"][40], 1e-3)
        self.assertEqual(check["layer42Exceeded"], [1])
        self.assertEqual(check["layer42Max"], 2.5e-5)
        self.assertEqual(check["finalExceeded"], [2])
        self.assertEqual(check["finalMax"], 1.0)
        self.assertEqual(check["finalSignDisagreements"], 1)
        self.assertEqual(check["exactLayer42Seeds"], 2)
        self.assertEqual(result["2vs1"]["maxByLayer"][12], 3.0)
        self.assertEqual(result["3vs0"]["maxByLayer"][12], 2.0)

    def test_promoted_pair_only_and_sign_at_zero(self):
        states, margins = _fixture()
        states[0, 4, 0, 0, 0] = 1e-11
        states[2, 5, 42, 2, 2] = 1e-12
        margins[0, 5, :3] = [1e-14, -1e-14, 1e-14]
        margins[1, 5, 0] = 1.1e-12
        result = analyze(states, margins)
        check = result["5vs4"]
        self.assertEqual(check["tolerance"], 1e-12)
        self.assertEqual(check["firstFailingLayer"], [0, None, None])
        self.assertEqual(check["finalExceeded"], [1])
        self.assertEqual(check["layer42Exceeded"], [])
        self.assertEqual(check["finalSignDisagreementsBySeed"], [2, 1, 0])
        self.assertEqual(check["finalSignDisagreements"], 3)
        for j in range(4):
            self.assertEqual(result[f"{j}vs4"]["firstFailingLayer"], [None] * 3)

    def test_signed_zeros_and_telescoping_roundoff(self):
        states, margins = _fixture()
        states[0, 3, 42, 0, 0] = -0.0
        states[1, 0, 13, 5, 7] = 1.0
        states[1, 1, 13, 5, 7] = 2.0**60
        margins[2, 0, 7] = 0.5
        margins[2, 1, 7] = 2.0**60
        result = analyze(states, margins)
        self.assertEqual(result["3vs2"]["exactLayer42Seeds"], 3)
        self.assertEqual(result["3vs2"]["bitExactLayer42Seeds"], 2)
        check = result["telescoping"]
        self.assertEqual(check["endpointMaxAbsResidual"], 1.0)
        self.assertEqual(check["finalMaxAbsResidual"], 0.5)
        self.assertEqual(check["maxAbsResidual"], 1.0)

    def test_identical_noncontiguous_inputs(self):
        states, margins = _fixture()
        states = states[::-1, ..., ::-1]
        margins = margins[:, :, ::-1]
        states.flags.writeable = margins.flags.writeable = False
        result = analyze(states, margins)
        self.assertEqual(result["telescoping"]["maxAbsResidual"], 0.0)
        for key, value in result.items():
            if key != "telescoping":
                self.assertEqual(value["firstFailingLayer"], [None] * 3)
                self.assertEqual(value["finalSignDisagreements"], 0)
                self.assertEqual(value["bitExactLayer42Seeds"], 3)

    def test_invalid_arrays(self):
        states, margins = _fixture()
        for x, y in (
            (None, margins),
            (states[:0], margins[:0]),
            (states[:, :, :42], margins),
            (states.astype(np.float32), margins),
            (states, margins[1:]),
            (states, margins.astype(np.float32)),
            (states, margins[:, :, :7]),
        ):
            with self.assertRaises(ValueError):
                analyze(x, y)
        for x in (states, margins):
            x.flat[0] = np.nan
            with self.assertRaises(ValueError):
                analyze(states, margins)
            x.flat[0] = 0
        margins[0, :2, 0] = [np.finfo(float).max, -np.finfo(float).max]
        with self.assertRaises(ValueError):
            analyze(states, margins)


if __name__ == "__main__":
    unittest.main()
