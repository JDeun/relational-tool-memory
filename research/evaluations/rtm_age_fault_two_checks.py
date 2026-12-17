"""Exhaustive two-action causal order and first-response access checks."""

import unittest
from itertools import product

import rtm_age_fault_two as study


class ReadOnce:
    def __init__(self, values, index):
        self.values = values
        self.index = index

    def __getitem__(self, key):
        assert key == self.index
        return self.values[key]


class TwoAuditTests(unittest.TestCase):
    def test_stream(self):
        for bits in product((False, True), repeat=8):
            conflict, disagrees = bits[:4], bits[4:]
            first = next((i for i, x in enumerate(conflict[:3]) if x), 2)
            choices, i = study.pick(conflict, ReadOnce(disagrees, first))
            self.assertEqual(first, i)
            for name, action in choices.items():
                a, c = study.PAIRS[action]
                self.assertEqual(a, i)
                self.assertLess(a, c)
                self.assertLessEqual(c, 3)
                later = list(conflict)
                later[c + 1 :] = [not v for v in later[c + 1 :]]
                self.assertEqual(study.pick(later, disagrees)[0][name], action)
            adaptive = choices["next"] if disagrees[first] else choices["conflict"]
            self.assertEqual(choices["adaptive"], adaptive)
