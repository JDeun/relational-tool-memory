import unittest
from string import ascii_letters, digits
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_order_native as native


class NativeOrder(unittest.TestCase):
    def test_literal_witnesses_and_final_outputs(self):
        self.assertEqual(native.STAGES, ("N", "U", "H"))
        self.assertEqual(native.PAIRS, (("U", "N"), ("H", "N"), ("U", "H")))
        parts = native.parts("A")
        self.assertEqual(parts, ("%EF%BC%A1", "&#xFF21;", "%26%23x41%3B"))
        with patch.object(native, "apply", side_effect=AssertionError):
            self.assertEqual(
                native.options("A"), (("Ａ", "A"), ("Ａ", "A"), ("&#x41;", "A"))
            )
            self.assertEqual(native.decode("A", ["Ａ", "A", "&#x41;"]), (0, 1, 0))
        self.assertEqual(native.apply("UHN", "|".join(parts)), "A|A|A")
        self.assertEqual(native.apply("NHU", "|".join(parts)), "Ａ|Ａ|&#x41;")

    def test_all_alphanumeric_witnesses_identify_six_orders(self):
        for ch in ascii_letters + digits:
            source = "|".join(native.parts(ch))
            seen = set()
            for order in native.ORDERS:
                outputs = native.apply(order, source).split("|")
                bits = native.decode(ch, outputs)
                expected = tuple(
                    int(order.index(a) < order.index(b)) for a, b in native.PAIRS
                )
                self.assertEqual(bits, expected)
                seen.add(bits)
                for i, output in enumerate(outputs):
                    self.assertEqual(
                        native.probe(order, ch, i), (native.parts(ch)[i], output)
                    )
            self.assertEqual(len(seen), 6)

    def test_probe_calls_pipeline_once_with_only_unrelated_stage_bypassed(self):
        with patch.object(native, "apply", wraps=native.apply) as run:
            for i, bypass in enumerate(("H", "U", "N")):
                source, _ = native.probe("HNU", "5", i)
                run.assert_called_once_with("HNU", source, bypass=bypass)
                run.reset_mock()

    def test_real_transforms_and_individual_bypass(self):
        source = "ﬀ|%2B+|&amp;"
        self.assertEqual(native.apply("NUH", source), "ff|++|&")
        self.assertEqual(native.apply("NUH", source, "N"), "ﬀ|++|&")
        self.assertEqual(native.apply("NUH", source, "U"), "ff|%2B+|&")
        self.assertEqual(native.apply("NUH", source, "H"), "ff|++|&amp;")

    def test_malformed_inputs(self):
        for ch in ("", "AA", "!", "Ａ", "é", "漢", "٠", b"A"):
            for function in (native.parts, native.options):
                with self.assertRaises(ValueError):
                    function(ch)
        for order in ("N", "NU", "NUN", "NUX", "UNHH"):
            with self.assertRaises(ValueError):
                native.apply(order, "")
        for bypass in ("", "NU", "X", ("H",)):
            with self.assertRaises(ValueError):
                native.apply("NUH", "", bypass)
        for index in (-1, 3, True, 1.0):
            with self.assertRaises(ValueError):
                native.probe("NUH", "z", index)
        with self.assertRaises(TypeError):
            native.decode("z", "zzz")
        for outputs in (["z", "z"], ["z"] * 4, ["z", "z", 3]):
            with self.assertRaises(ValueError):
                native.decode("z", outputs)
        for i in range(3):
            outputs = ["z"] * 3
            outputs[i] = "unrecognized"
            with self.assertRaises(ValueError):
                native.decode("z", outputs)
