"""Hand examples only. No JETTY task generator, archive, or reliability run."""

import sys
import unittest
from fractions import Fraction as F
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_jetty_risk as risk

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import rtm_repair_memodaydory_cove_risk as cove


class JettyExact(unittest.TestCase):
    def test_split_reports_do_not_triple_the_transition(self):
        delta = F(1, 4)
        for independent in (False, True):
            p = risk._prior(2, delta, independent)
            self.assertEqual(p, F(7, 10))
            self.assertEqual(risk._posterior(p, 0), F(7, 34))
            self.assertEqual(risk._posterior(p, 1), F(21, 22))

    def test_unanimous_and_contradicted(self):
        delta = F(1, 4)
        actual = risk._prior(3, delta)
        naive = risk._prior(3, delta, True)
        self.assertEqual(actual, F(547, 730))
        self.assertEqual(naive, F(343, 370))
        self.assertEqual(naive - actual, risk._gap(3, delta))
        # With one fresh zero, only the independent model still predicts one.
        self.assertLess(risk._posterior(actual, 0), F(1, 2))
        self.assertGreater(risk._posterior(naive, 0), F(1, 2))

    def test_negative_signal_and_complement(self):
        delta = F(7, 8)
        self.assertEqual(risk._prior(3, delta), F(46, 365))
        self.assertEqual(risk._prior(3, delta, True), F(1, 65))
        self.assertEqual(risk._gap(0, delta), -risk._gap(3, delta))
        self.assertLess(risk._gap(3, delta), 0)

    def test_off_grid_exact_update(self):
        self.assertEqual(risk._check(F(1, 3)), 16)
        self.assertEqual(risk._check(F(4, 5)), 16)

    def test_one_artificial_history(self):
        # The true call masses are 3/4,1/4. The misspecified model expects
        # equal masses, and guesses the wrong side on both branches.
        actual = {"toy": [[F(3, 4), F(0)], [F(0), F(1, 4)]]}
        wrong = {"toy": [[F(0), F(1, 2)], [F(1, 2), F(0)]]}
        before = risk._evaluate(actual, wrong, False)
        self.assertEqual(before["correct"]["accuracy"], F(3, 4))
        self.assertEqual(before["independent"]["accuracy"], F(3, 4))
        self.assertEqual(before["brierGap"], F(1, 16))
        self.assertEqual(before["overconfidenceGap"], F(-1, 4))
        after = risk._evaluate(actual, wrong, True)
        self.assertEqual(after["accuracyGap"], -1)
        self.assertEqual(after["independent"]["overconfidence"], 1)
        self.assertEqual(after["maxProbabilityError"], 1)

    def test_true_mass_for_both_methods(self):
        # The wrong model's accuracy is 3/4 under the true law, not 1/2.
        zero = F(0)
        actual = {"toy": [[F(3, 4), zero], [zero, F(1, 4)]]}
        wrong = {"toy": [[F(1, 2), zero], [F(1, 2), zero]]}
        after = risk._evaluate(actual, wrong, True)
        self.assertEqual(after["independent"]["accuracy"], F(3, 4))
        self.assertEqual(after["brierGap"], F(1, 4))


@unittest.skipIf(np is None, "requires NumPy")
class JettyAudit(unittest.TestCase):
    def setUp(self):
        self.rows = [
            [[[0, 1], [1, 0], [0, 1]] for _ in range(4)] + [s, [0, 0, 1]]
            for s in range(4)
        ]

    def test_only_convention_changes(self):
        with patch.object(cove, "_WORLDS", 4):
            actual, roles, forms, signals = risk._panel(self.rows)
            baseline, *other = cove._panel(self.rows)
        np.testing.assert_array_equal(actual[:, :3], baseline[:, :3])
        np.testing.assert_allclose(
            actual[::48, 3], [729 / 730, 547 / 730, 0.5, 46 / 365]
        )
        np.testing.assert_allclose(actual[12::48, 3], 1 - actual[::48, 3])
        np.testing.assert_allclose(actual[24::48, 3], actual[::48, 3])
        for a, b in zip((roles, forms, signals), other, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_action_replay_uses_only_frozen_branches(self):
        class Private:
            def __getitem__(self, key):
                if key != "toy_chosen_internal":
                    raise AssertionError("Unexpected private access")
                return np.full((192, 5), 0.5)

        fake = SimpleNamespace(ARMS=("internal",), SEEDS=("toy",))
        with (
            patch.object(cove, "_WORLDS", 4),
            patch.dict(sys.modules, {"rtm_repair_memodaydory_jetty_grade": fake}),
        ):
            audit = risk.audit(self.rows, {"toy": {"internal": "4" * 192}}, Private())
        table = audit["toy"]["internal"]
        self.assertEqual(table["all"]["rows"], 192)
        self.assertEqual(table["all"]["brier"], 0.25)
        self.assertEqual(table["byForm"]["explicit"]["rows"], 64)
        self.assertAlmostEqual(
            table["bySignal"]["1"]["roleBrierExcess"],
            1 / 12 + 2 / 3 * (547 / 730 - 0.5) ** 2,
        )
        self.assertAlmostEqual(table["bySignal"]["2"]["roleBrierExcess"], 1 / 12)
