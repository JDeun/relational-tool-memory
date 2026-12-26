"""BRIDLE hand cases independent of the full factorial design."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_bridle as b


class PairedHistory(unittest.TestCase):
    def test_inverted_probe_and_sign(self):
        events = (b.Event(0, 1, 1), b.Event(1, 0, 1), b.Event(2, 1, 1))
        state = b.infer(events, ((0, 1), (1, 0)))
        self.assertEqual(state, b.Relation(b.B, 1, Fraction(0), 1, Fraction(0), False))
        self.assertEqual(state.predict(3), 0)

    def test_unidentified(self):
        events = tuple(b.Event(j, 1, 0) for j in range(4))
        self.assertIsNone(b.infer(events, ()))
        self.assertIsNone(b.infer(events, ((0, 1), (1, 1))))
        self.assertIsNone(b.infer(events + (b.Event(2, 0, 0),), ((0, 0),)))
        self.assertIsNone(b.infer(events[:2], ((0, 0),)))

    def test_fourth_intervention(self):
        for provisional, corrected in ((b.XOR, b.OR), (b.AND, b.ZERO)):
            with self.subTest(relation=provisional):
                base = tuple(b.Event(j, provisional[j], 0) for j in range(3))
                prior = b.infer(base, ((0, 0),))
                self.assertEqual(prior.table, provisional)
                self.assertFalse(prior.tested)
                extra = (b.Event(3, corrected[3], 0),)
                state = b.infer(base + extra, ((0, 0),))
                self.assertTrue(state.tested)
                self.assertEqual(state.table, corrected)
                self.assertEqual(b.infer(base, ((0, 0),)), prior)

    def test_noise_inversion(self):
        # Observed error 5/16, independent reference mismatch 1/8.
        log = tuple(
            b.Event(j, b.A[j] ^ int(i < 5), 0) for j in range(4) for i in range(16)
        )
        ref = ((0, 1),) + ((0, 0),) * 7
        fitted = b.infer(log, ref)
        self.assertEqual(fitted.table, b.A)
        self.assertEqual(fitted.drift, Fraction(1, 4))
        self.assertEqual(fitted.error, Fraction(1, 8))
        self.assertEqual(fitted, b.infer(tuple(reversed(log)), ref))

    def test_pairing(self):
        log = (b.Event(0, 0, 0), b.Event(0, 1, 1))
        self.assertEqual(b._marginals(log), 4)
        with self.assertRaises(ArithmeticError):
            b._marginals((log[0],))
