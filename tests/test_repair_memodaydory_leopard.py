"""Hand-constructed controls for the one-head readout study."""

import unittest

import rtm_repair_memodaydory_leopard as l


class ReadoutTests(unittest.TestCase):
    def test_weight(self):
        # For (+,-,+) the four signed means have numerators 5,-3,-7,7.
        self.assertEqual(l.weight((1, -1, 1), (1, -1, -1, 1)), 13 * 11 * 15 * 15)
        self.assertEqual(sum(l.weight((-1, 1, -1), o) for o in l.j.OBSERVATIONS), 16**4)

    def test_first_device(self):
        h, i, w, signs = next(l.law())
        self.assertEqual((h, i), (0, 0))
        self.assertEqual(w, 13 * 15 * 1 * 15)
        self.assertEqual(signs, "0" * 16 + "1" * 16)

    def test_sign_validation(self):
        row = {name: {"codes": "0" * 512} for name in l.METHODS}
        nets = dict.fromkeys(l.SEEDS, row)
        with self.assertRaises(ArithmeticError):
            l.frozen(nets, "1" * 512)
        row["local_uniform_sum"] = {"codes": "0" * 511 + "2"}
        with self.assertRaises(ValueError):
            l.frozen(nets, "0" * 512)

    def test_paired_controls(self):
        cases = ((0, 0, 1, "0" * 32), (1, 1, 3, "1" * 32))
        rules = {k: {"a": "0" * 64} for k in l.METHODS}
        metrics = {k: {"accuracy": "1/4"} for k in l.METHODS}
        rules["skip_soft_fp64"] = {"a": "1" * 64}
        metrics["skip_soft_fp64"] = {"accuracy": "3/4"}
        pairs = l.compare(rules, cases, metrics)
        better = pairs["skip_soft_fp64"]
        self.assertEqual(better["local_soft_fp64"]["mean"], "1/2")
        self.assertEqual(better["skip_soft_slot"]["fixes"], "3/4")
        self.assertEqual(better["skip_soft_sum"]["state_losses"], [0])
        self.assertEqual(pairs["skip_soft_bf16"]["skip_soft_fp64"]["mean"], "-1/2")
