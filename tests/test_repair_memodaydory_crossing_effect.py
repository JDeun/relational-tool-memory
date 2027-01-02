"""Hand-constructed traces. No runner, model, random fixtures or target labels."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_crossing_effect import effect


def mock(cases=1, dtype=np.float32):
    shape = (cases, 7, 8)
    data = {k: np.zeros(shape, dtype) for k in ("point", "signal", "shift")}
    data.update({k: np.zeros((*shape, 2), dtype) for k in ("h42", "delta", "shadow")})
    data["bits"] = np.zeros(shape, bool)
    data["transfer"] = np.zeros(shape, bool)
    data["exit"] = np.full(shape, 51, np.int64)
    data["gate"] = np.full((cases, 7, 4), 0.5, dtype)
    data["gate"][:, 5] = 0
    data["h42"][..., 1] = 1
    data["delta"][:, 0, ::2, 0] = 0.025
    data["delta"][:, 0, 1::2, 0] = -0.025
    data["delta"][:, 2] = -data["delta"][:, 0]
    data["shadow"][:, 4] = data["delta"][:, 0]
    data["shift"][:, 3, ::2] = 0.2
    data["shift"][:, 3, 1::2] = -0.2
    data["signal"][:, 3] = data["shift"][:, 3]
    data["point"][:] = -0.5
    data["point"][:, 3] += data["shift"][:, 3]
    return data


def middle(data, case, arm, pairs):
    for pair in pairs:
        index = np.s_[case, arm, 2 * pair : 2 * pair + 2]
        data["exit"][index] = 46
        data["signal"][index] = (0.25, 0.1)
        data["point"][index] = (0.25, 0.1)
        data["transfer"][index] = (False, True)
        data["bits"][index] = (True, False)


class CrossingEffect(unittest.TestCase):
    def test_compacted_work_and_exclusive_advantage(self):
        for dtype, tol in ((np.float32, 2e-5), (np.float64, 1e-12)):
            data = mock(2, dtype)
            middle(data, 0, 0, range(4))
            middle(data, 0, 4, [2, 3])
            middle(data, 1, 0, [0])
            middle(data, 1, 1, [0])
            middle(data, 1, 4, [0])
            result = effect(data)
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            stats = result["paths"]["learned"]
            self.assertEqual(stats["exit_rows"], [0, 10, 6])
            self.assertEqual(stats["transfers"], [0, 5, 0])
            self.assertEqual(stats["batches_with_final"], 1)
            self.assertEqual(stats["row_layers_by_case"], [32, 62])
            self.assertEqual(stats["token_layers_by_case"], [288, 558])
            self.assertEqual(stats["row_layers"], 94)
            self.assertEqual(stats["token_layers"], 846)
            versus = result["relative_to"]["plain"]
            self.assertEqual(versus["row_layer_difference"], -40)
            self.assertEqual(versus["token_layer_difference"], -360)
            self.assertEqual(versus["final_batch_difference"], -1)
            self.assertEqual(
                versus["answers_changed"], [[0, i] for i in range(0, 8, 2)]
            )
            self.assertEqual(result["exclusiveEarlier"], [[0, i] for i in range(4)])
            self.assertEqual(result["maxAbsSignalDifference"], 0.25)
            self.assertEqual(result["signalTolerance"], tol)
            self.assertEqual(result["signalBeyondTolerance"], 4)
            self.assertTrue(result["workCandidate"])

    def test_batches_can_get_worse_despite_fewer_rows(self):
        data = mock(3)
        for arm in (1, 3, 4):
            middle(data, 0, arm, range(4))
        for case in (1, 2):
            middle(data, case, 0, range(3))
        report = effect(data)
        self.assertEqual(report["exclusiveLater"], [[0, j] for j in range(8)])
        self.assertEqual(
            report["relative_to"]["plain"]["later"], report["exclusiveLater"]
        )
        self.assertTrue(report["lessWork"])
        self.assertFalse(report["noMoreFinalBatches"])
        self.assertFalse(report["workCandidate"])

    def test_no_exclusive_exit_and_direct_tie(self):
        data = mock()
        middle(data, 0, 0, [0, 1])
        middle(data, 0, 1, [0])
        middle(data, 0, 4, [1])
        report = effect(data)
        self.assertEqual(report["exclusiveEarlier"], [])
        self.assertTrue(report["lessWork"])
        self.assertFalse(report["workCandidate"])
        middle(data, 0, 0, [2])
        middle(data, 0, 3, [0, 1, 2])
        report = effect(data)
        self.assertEqual(report["exclusiveEarlier"], [[0, 4], [0, 5]])
        self.assertFalse(report["lessWork"])
        self.assertFalse(report["workCandidate"])

    def test_first_cut_zero_exception_and_fallback(self):
        data = mock()
        # The weak second endpoint stays in the zero arm when its peer exits.
        for k in ("shift", "signal", "delta", "shadow"):
            data[k][:, :, :4] = 0
        for arm in range(7):
            data["exit"][0, arm, 0] = 42
            data["point"][0, arm, 0] = -0.25
            if arm != 5:
                data["exit"][0, arm, 1] = 42
                data["point"][0, arm, 1] = 0
                data["transfer"][0, arm, 1] = True
                data["bits"][0, arm, 1] = True
        # A zero gate allows a lone strong exit at 46. Both rows had rule edits.
        data["gate"][0, :, 1] = 0
        data["delta"][0, :6, 2:4, 1] = (0.01, -0.01)
        data["exit"][0, :, 2] = 46
        data["signal"][0, :, 2] = -0.25
        data["point"][0, :, 2] = -0.25
        report = effect(data)
        self.assertEqual(report["paths"]["learned"]["transfers"], [1, 0, 0])
        self.assertEqual(report["paths"]["zero"]["exit_rows"], [1, 1, 6])
        self.assertEqual(report["relative_to"]["zero"]["exit_disagreements"], 1)
        self.assertEqual(report["relative_to"]["zero"]["earlier"], [])
        data["signal"][0, 1, 1] = 0.01
        with self.assertRaises(ValueError):
            effect(data)

    def test_tolerance_and_no_suffix(self):
        data = mock(dtype=np.float64)
        data["signal"][0, 0, 0] = 1e-12
        data["signal"][0, 0, 1] = np.nextafter(1e-12, 1.0)
        self.assertEqual(effect(data)["signalBeyondTolerance"], 1)
        for k in ("shift", "signal", "delta", "shadow"):
            data[k].fill(0)
        data["point"].fill(-0.25)
        data["exit"].fill(42)
        result = effect(data)
        for stats in result["paths"].values():
            self.assertEqual(stats["row_layers"], 0)
            self.assertEqual(stats["batches_with_suffix"], 0)
        self.assertFalse(result["workCandidate"])

    def test_reject_bad_traces(self):
        for key, index, value in (
            ("h42", (0, 1, 0, 0), -0.0),
            ("gate", (0, 5, 0), 0.25),
            ("gate", (0, 1, 0), 0.125),
            ("signal", (0, 0, 0), 0.249),
            ("point", (0, 0, 1), 0.2),
            ("exit", (0, 0, 1), 51),
            ("exit", (0, 3, 0), 42),
            ("exit", (0, 0, 4), 47),
            ("transfer", (0, 0, 2), True),
            ("transfer", (0, 0, 1), False),
            ("bits", (0, 0, 1), True),
            ("bits", (0, 0, 2), True),
            ("delta", (0, 2, 0, 0), 0.2),
            ("shadow", (0, 4, 1, 0), 0.01),
            ("shift", (0, 3, 3), np.nan),
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                data = mock()
                middle(data, 0, 0, [0])
                data[key][index] = value
                effect(data)
        for key, bad in (
            ("bits", np.zeros((1, 7, 8), np.int8)),
            ("h42", np.zeros((1, 7, 8, 0), np.float32)),
            ("gate", np.zeros((1, 7, 8), np.float32)),
            ("signal", np.zeros((1, 7, 8), np.float64)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                effect({**mock(), key: bad})
