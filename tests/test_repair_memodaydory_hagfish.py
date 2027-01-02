import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hagfish as m


class ToyCalibration(unittest.TestCase):
    def setUp(self):
        # Separate toy problem. Guess the environment itself, without tool probes.
        self.rates = (Q(1, 4), Q(3, 4))
        self.states = {}
        for n in range(3):
            for k in range(n + 1):
                stay = Q(7 * 3 ** (n - k), 7 * 3 ** (n - k) + 3**k)
                self.states[n, k] = m.State(
                    stay,
                    tuple(
                        m.Value(Q(right), Q())
                        for right in (stay >= Q(1, 2), stay < Q(1, 2))
                    ),
                )

    def test_option_to_stop(self):
        fixed = m.fixed(self.rates, self.states, 2)
        result = m.compare(self.rates, self.states, fixed, 12)
        self.assertEqual(result["optimal_fixed_m"], 0)
        self.assertEqual(result["one_then_stop_gross"], "0")
        self.assertEqual(result["one_then_optimal_net_gain"], "3/128")
        self.assertEqual(result["conditional"]["mixture"]["expected_checks"], "21/16")

    def test_path_counts(self):
        values, buy, _, _ = m.backward(self.rates, self.states, 2, 12)
        self.assertEqual(buy, {(0, 0), (1, 1)})
        self.assertEqual(values[0].calibration, Q(5, 4))
        self.assertEqual(values[1].calibration, Q(7, 4))
        self.assertEqual(m.forward(self.rates, self.states, 2, buy), values)

    def test_tie_stops(self):
        zero = m.Value(Q(), Q())
        gain = m.Value(Q(1, 8), Q())
        states = {
            (0, 0): m.State(Q(1, 2), (zero, zero)),
            (1, 0): m.State(Q(1, 2), (gain, gain)),
            (1, 1): m.State(Q(1, 2), (gain, gain)),
        }
        _, buy, tied, _ = m.backward(self.rates, states, 1, 1)
        self.assertFalse(buy)
        self.assertEqual(tied, {(0, 0)})

    def test_off_grid_mixture(self):
        rates, states = m.setup(Q(1, 3), 2)
        row = m.fixed(rates, states, 2)[2]
        self.assertEqual(
            m.mixture(row).per_tool, m.a.calibration(Q(1, 3), "xor", 2).mixture
        )
