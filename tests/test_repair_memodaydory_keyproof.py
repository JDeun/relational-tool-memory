"""Synthetic keys, paired cache replies and numerical tie boundaries."""

import json
import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaydory_keyplan import compile_plan, preference
from rtm_repair_memodaydory_keyproof import _site, verify


class Retry(dict):
    def __missing__(self, state):
        return 1 if state[0] else 2 if state[1] else 0


class Delayed(dict):
    def __missing__(self, state):
        # Query new sites until three replies are available. Resolve a
        # disagreement first when several different singletons are outstanding.
        return 0 if sum(state) < 3 or not any(state[:2]) else 2 if state[1] else 1


class Beliefs(dict):
    def __missing__(self, state):
        return [
            0.5,
            np.nextafter(0.5, 0.0),
            np.nextafter(0.5, 1.0),
            *(float(n > 0) for n in state[2:]),
        ]


class KeyProof(unittest.TestCase):
    def test_all_latent_outcomes_at_a_site(self):
        # Draw both errors, the copy coin and the refresh coin separately.
        for q, c, k, selected in product((1, 12), range(3), range(2), range(2)):
            e = 13 - q
            masses = np.zeros((2, 2), int)
            for bits in product(range(2), repeat=5):
                change, first, other, copy, refresh = bits
                mass = prod(
                    count if bit else size - count
                    for bit, count, size in zip(
                        bits, (q, e, e, c, 3), (32, 32, 32, 2, 4), strict=True
                    )
                )
                use_copy = copy and not (refresh and selected == k)
                masses[change ^ first, change ^ (first if use_copy else other)] += mass
            for a, b in np.ndindex(2, 2):
                world = (q, c, k)
                self.assertEqual(_site((a,), 1, world), masses[a].sum())
                self.assertEqual(
                    _site((a, b, 0, selected, 1 - selected), 1, world), masses[a, b]
                )

    def test_immediate_and_delayed_retries(self):
        for actions in (Retry(), Delayed()):
            belief = Beliefs()
            plan = compile_plan(actions, belief)
            audit = verify(plan, actions, belief, preference())
            self.assertTrue(audit["reproduced"])
            self.assertEqual(Fraction(audit["preferenceExact"]), preference())
            self.assertAlmostEqual(
                audit["informedPrior"], 0.375 + float(preference()) / 4
            )
            self.assertEqual(audit["normalizedWorlds"], 36)
            self.assertEqual(audit["terminalTies"], 256)
            self.assertGreater(audit["tieNodes"][0], 0)
            self.assertGreater(audit["retryNodes"], 0)
            for gap in audit["closestNonTieToHalf"]:
                self.assertGreater(gap, 0)
            json.dumps(audit, allow_nan=False)

    def test_no_second_reads(self):
        table = defaultdict(int)
        reader = Beliefs()
        result = verify(compile_plan(table, reader), table, reader, preference())
        self.assertEqual(result["retryNodes"], 0)
        self.assertEqual(result["closestNonTieToHalf"], [None, None])
        self.assertEqual(result["invertNodes"], [0, 0])

    def test_corrupt_action_tie_switch_and_terminal_bits(self):
        table, reader = Retry(), Beliefs()
        original = compile_plan(table, reader)
        # An exact tie must retain the initial key. A matched first pair
        # favors switching only for the current-only policy on this prefix.
        self.assertEqual(original["key"][1, 32], 0)
        self.assertEqual(original["key"][1, 8], 1)
        for field, idx in (
            ("action", 0),
            ("action", 2),
            ("key", (0, 1)),
            ("key", (0, 2)),
            ("key", (1, 32)),
            ("key", (1, 8)),
            ("key", (2, 128)),
            ("flip", (255, 0)),
            ("flip", (10, 1)),
            ("flip", (85, 2)),
        ):
            altered = original[field].copy()
            altered[idx] = not altered[idx]
            with self.subTest(field=field, idx=idx), self.assertRaises(ValueError):
                verify({**original, field: altered}, table, reader, preference())
        with self.assertRaises(ValueError):
            verify(original, table, reader, preference() + Fraction(1, 10**30))

    def test_malformed_reader_and_capture(self):
        table, reader = Retry(), Beliefs()
        plan = compile_plan(table, reader)
        for key, invalid in (
            ("action", plan["action"][:-1]),
            ("flip", plan["flip"].astype(np.int8)),
            ("key", plan["key"].T),
        ):
            with self.assertRaises(ValueError):
                verify({**plan, key: invalid}, table, reader, preference())
        with self.assertRaises(ValueError):
            verify(plan, table, defaultdict(lambda: [np.nan] * 6), preference())
        # Even a matching action array must not legitimize an unavailable retry.
        plan["action"][1] = 1
        with self.assertRaises(ValueError):
            verify(plan, {(0,) * 5: 1}, reader, preference())
