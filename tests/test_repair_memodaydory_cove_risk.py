"""Independent toy COVE histories and pre-call forecasts only."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import rtm_repair_memodaydory_cove_risk as risk


def _history():
    # E0 has three positive reports, E1 one, W two, C none.
    def pairs(n):
        return [[1, int(i >= n)] for i in range(3)]

    return [[pairs(3), pairs(1), pairs(2), pairs(0), s, [0, 1, 0]] for s in range(4)]


@unittest.skipIf(np is None, "requires NumPy")
class CoveRisk(unittest.TestCase):
    def test_independent_reference(self):
        self.assertEqual(risk.verify(), 793)

    def test_conditioned_means(self):
        with patch.object(risk, "_WORLDS", 4):
            means, signal = risk._means(_history())
        np.testing.assert_array_equal(signal, [0, 1, 2, 3])
        # At error 80% three zeros count as evidence for C=1.
        np.testing.assert_allclose(means[:, 3], [1 / 730, 27 / 370, 1 / 2, 64 / 65])
        np.testing.assert_allclose(means[0, :3], [343 / 370, 0.3, 0.8])

    def test_roles_and_flips(self):
        with patch.object(risk, "_WORLDS", 4):
            means, conditional, form, signal = risk._panel(_history())
        grid, role, lane = risk._grid(means, conditional)
        self.assertEqual(grid.shape, (192, 5, 5))
        np.testing.assert_array_equal(form[:6], [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(signal[::48], [0, 1, 2, 3])
        np.testing.assert_allclose(
            role[:6], [1 / 730, 729 / 730, 0, 1, 1 / 730, 729 / 730]
        )
        np.testing.assert_allclose(role[:12], role[24:36])
        np.testing.assert_allclose(lane[:12], 1 - lane[24:36])
        np.testing.assert_allclose(
            role[12:18], [729 / 730, 1 / 730, 0, 1, 729 / 730, 1 / 730]
        )
        np.testing.assert_allclose(role[:6], role[6:12])
        np.testing.assert_allclose(lane[:6], lane[6:12])

    def test_reversed_decisions_vs_wrong_action(self):
        # Both effects are fair and only E0 matters. The first record observes
        # E0 but interprets both responses backwards. The second observes E1.
        m = np.array([[0.5, 0.5, 0, 0]] * 2, dtype=float)
        roles = np.zeros((2, 2))
        record = np.array([[0, 0, 0.5, 0.8, 0.2], [0, 0, 0.5, 0.5, 0.5]])
        got = risk._risk(*risk._grid(m, roles), "01", record)
        for name, want in {
            "accuracy": [0.2, 0.5],
            "brier": [0.52, 0.25],
            "priorAccuracy": [0.5] * 2,
            "priorBrier": [0.25] * 2,
            "bestAccuracy": [0.8] * 2,
            "bestBrier": [0.16] * 2,
            "accuracyChoiceLoss": [0, 0.3],
            "accuracyInferenceLoss": [0.6, 0],
            "brierChoiceLoss": [0, 0.09],
            "brierInferenceLoss": [0.36, 0],
            "wrongToCorrect": [0.1, 0],
            "correctToWrong": [0.4, 0],
            "deferRate": [0, 1],
            "callRate": [1, 1],
        }.items():
            np.testing.assert_allclose(got[name], want, atol=1e-12)

    def test_skip_accurate_but_inferior_brier(self):
        # A negative probe on E0 still leaves probability 9/13 of success.
        # The accuracy-optimal skip sacrifices information for calibration.
        m = np.array([[0.9, 0, 0, 0]])
        grid = risk._grid(m, np.zeros((1, 2)))
        row = risk._risk(*grid, "4", [[0, 0, 0.9, 0.9, 0.9]])
        self.assertAlmostEqual(row["accuracyChoiceLoss"][0], 0)
        self.assertAlmostEqual(row["brierChoiceLoss"][0], 729 / 48100)
        self.assertAlmostEqual(row["brierInferenceLoss"][0], 0)
        self.assertAlmostEqual(row["callRate"][0], 0)

    def test_decision_boundary_and_marginal_errors(self):
        m = np.array([[0.0, 1.0, 1.0, 0.0]] * 2)
        near = 0.5 + 5e-13
        record = [[0.25, 0.75, near, near, near], [0, 1, 0.6, 0.6, 0.6]]
        row = risk._risk(*risk._grid(m, np.zeros((2, 2))), "44", record)
        np.testing.assert_allclose(row["roleBrierExcess"], [1 / 16, 0])
        np.testing.assert_allclose(row["laneBrierExcess"], [1 / 16, 0])
        np.testing.assert_allclose(row["accuracy"], [0, 1])
        np.testing.assert_allclose(row["deferRate"], [1, 1])

    def test_only_sealed_fields_and_aggregate_output(self):
        class Private:
            def __getitem__(self, key):
                if key not in ("toy_chosen_internal", "toy_chosen_edited"):
                    raise AssertionError("Touched a non-policy field")
                return np.full((192, 5), 0.5)

        arms = ("internal", "edited")
        choices = {"toy": {arm: "4" * 192 for arm in arms}}
        with patch.multiple(risk, _WORLDS=4, SEEDS=("toy",), ARMS=arms):
            report = risk.audit(_history(), choices, Private())["toy"]
        internal = report["internal"]
        self.assertEqual(internal, report["edited"])
        self.assertEqual(set(internal), {"all", "bySignal", "byForm"})
        self.assertEqual(internal["all"]["rows"], 192)
        self.assertEqual(internal["all"]["brier"], 0.25)
        self.assertEqual(internal["byForm"]["alias"]["rows"], 64)
        self.assertEqual(internal["byForm"]["explicit"]["roleBrierExcess"], 0.25)
        self.assertAlmostEqual(internal["bySignal"]["2"]["roleBrierExcess"], 1 / 12)
        self.assertEqual(internal["bySignal"]["1"]["rows"], 48)

        def numeric(node):
            if type(node) is dict:
                for child in node.values():
                    numeric(child)
            else:
                self.assertIn(type(node), (float, int))
                self.assertTrue(np.isfinite(node))

        numeric(report)

    def test_invalid_streams(self):
        grid = risk._grid(np.array([[0.5] * 4]), np.array([[0.0, 1.0]]))
        for action, record in [
            ("0", [[0] * 4]),
            ("0", [[0, 0, 0, 0, float("nan")]]),
            ("3", [[0, 0, 0, -1, 0]]),
            ("4", [[0, 0, 1, 0, 0]]),
            ("5", [[0] * 5]),
            ("00", [[0] * 5]),
        ]:
            with (
                self.subTest(action=action, record=record),
                self.assertRaises(ValueError),
            ):
                risk._risk(*grid, action, record)
