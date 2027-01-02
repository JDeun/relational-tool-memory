import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_order_four as four


def combined(i, ch):
    return four.apply(four.ORDERS[i], "|".join(four.parts(ch)))


class OrderFour(unittest.TestCase):
    def test_double_struck_exceptions_and_case_folding(self):
        self.assertEqual(four.parts("2")[3:], ("%43", "&#x43;", "ℂ"))
        self.assertEqual(four.parts("7")[3:], ("%48", "&#x48;", "ℍ"))
        self.assertEqual(four.parts("5")[3:], ("%46", "&#x46;", "𝔽"))
        self.assertEqual(four.parts("8")[3:], ("%49", "&#x49;", "𝕀"))
        self.assertEqual(four.apply("NUHF", "ℂ|ℍ|ß"), "c|h|ss")
        self.assertEqual(four.apply("FNUH", "ℂ|ℍ|ß"), "C|H|ss")
        self.assertEqual(four.apply("NUHF", "ℂ|ℍ|ß", "F"), "C|H|ß")

    def test_all_combined_outputs_identify_order_and_match_single_probes(self):
        self.assertEqual(four.STAGES, ("N", "U", "H", "F"))
        self.assertEqual(four.CH, ("2", "5", "8"))
        self.assertEqual(
            four.PAIRS,
            (("U", "N"), ("H", "N"), ("U", "H"), ("U", "F"), ("H", "F"), ("N", "F")),
        )
        self.assertEqual(len(four.ORDERS), 24)
        for ch in four.CH:
            seen = set()
            for i, order in enumerate(four.ORDERS):
                outputs = combined(i, ch).split("|")
                bits = four.decode(ch, outputs)
                expected = tuple(
                    int(order.index(a) < order.index(b)) for a, b in four.PAIRS
                )
                self.assertEqual(bits, expected)
                seen.add(bits)
                for k, text in enumerate(outputs):
                    self.assertEqual(
                        four.probe(order, ch, k), (four.parts(ch)[k], text)
                    )
            self.assertEqual(len(seen), 24)

    def test_each_probe_bypasses_both_irrelevant_stages_once(self):
        with patch.object(four, "apply", wraps=four.apply) as run:
            for i, pair in enumerate(four.PAIRS):
                hidden = tuple(stage for stage in four.STAGES if stage not in pair)
                source, _ = four.probe("FUNH", "5", i)
                run.assert_called_once_with("FUNH", source, bypass=hidden)
                run.reset_mock()

    def test_invalid_arguments_and_outputs(self):
        for ch in ("x", "12", "", "２"):
            with self.assertRaises(ValueError):
                four.parts(ch)
        for bypass in ("X", ("N", "N"), ("N", "X"), ("N", "F", "U")):
            with self.assertRaises(ValueError):
                four.apply("NUHF", "a", bypass)
        with self.assertRaises(ValueError):
            four.apply("NUHH", "a")
        with self.assertRaises(ValueError):
            four.probe("NUHF", "2", 6)
        with self.assertRaises(ValueError):
            four.decode("2", ["2"] * 5)
        with self.assertRaises(ValueError):
            four.decode("2", ["2", "2", "2", "C", "C", "unknown"])

    def test_provider_uses_only_requested_phase_on_synthetic_fixture(self):
        small = tuple((3, 15, 22, 1, 0, mode) for mode in range(3))
        with patch.object(four, "worlds", return_value=small):
            observed = four.Provider()
            outcome = four.Provider(outcomes=True)
        old = tuple(combined(i, "2") for i in (3, 15, 3, 3, 15))
        for i, (anchor, linked) in enumerate(((3, 3), (22, 3), (22, 22))):
            self.assertEqual(observed.history(i), (*old, combined(anchor, "2")))
            for peer, order in enumerate((15, linked)):
                for k, text in enumerate(combined(order, "5").split("|")):
                    self.assertEqual(observed.probe(i, peer, k), text)
            self.assertEqual(
                outcome.targets(i), (combined(linked, "8"), combined(15, "8"))
            )
        with patch.object(four, "apply", side_effect=AssertionError):
            for call in (observed.history, outcome.targets):
                with self.assertRaises(ValueError):
                    call(0)
            with self.assertRaises(ValueError):
                observed.probe(0, 1, 5)
            with self.assertRaises(PermissionError):
                outcome.history(0)
            with self.assertRaises(PermissionError):
                outcome.probe(0, 0, 1)
            with self.assertRaises(PermissionError):
                observed.targets(0)
