"""Synthetic query trees only. No policy generation, archives or trial draws."""

import json
import unittest
from fractions import Fraction as F
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_keyexact as audit


def _tree(repeat):
    action = np.zeros(256, np.int8)
    key = np.full((3, 256), -1, np.int8)
    if repeat:
        # Read four distinct sites twice, regardless of the answers.
        for node in range(1, 256):
            if (node.bit_length() - 1) % 2:
                action[node] = 1 + node % 2
                key[:, node] = 0
    return {"action": action, "key": key, "flip": np.zeros((256, 6), bool)}


def _evaluate(tree, pref=F(3, 4)):
    with patch.object(audit, "_preference", return_value=pref):
        result = audit.expected(tree)
    json.dumps(result, allow_nan=False)
    return result


class ExactKeyStudy(unittest.TestCase):
    def test_fresh_reads_ignore_all_keys(self):
        tree = _tree(False)
        tree["flip"][:, 2] = True
        result = _evaluate(tree)
        hits = np.asarray(result["hits"])
        self.assertEqual(hits.shape, (4, 3, 2, 6))
        for twin, (q, e) in enumerate(((1, 12), (12, 1))):
            direct = 24 * (1 - q / 32) + 8 * (1 - e / 32)
            np.testing.assert_array_equal(hits[:, :, twin], direct)
        self.assertEqual(result["passes"], [False, False, True])
        self.assertFalse(result["primary"])

    def test_both_mismatches_trigger_a_flip(self):
        tree = _tree(True)
        tree["flip"][:, 5] = True
        hits = np.asarray(_evaluate(tree)["hits"])
        for twin, (q, e) in enumerate(((1 / 32, 12 / 32), (12 / 32, 1 / 32))):
            for copy, rho in enumerate((0, 0.5, 1)):
                for link, right in enumerate((0.75, 0.5, 0.25, 0)):
                    for arm, prob in enumerate((0, 0.5, right, 0.5, 0.5, right)):
                        shared = rho * (1 - 0.75 * prob) if link != 3 else rho
                        bonus = shared * e * (1 - e)
                        rescued = q * ((1 - e) ** 2 + bonus)
                        harmed = (1 - q) * (e**2 + bonus)
                        expected = 32 * (1 - q) + 4 * (rescued - harmed)
                        self.assertEqual(hits[link, copy, twin, arm], expected)

        # A gain too small to survive float conversion must still count.
        tiny = _evaluate(tree, F(1, 2) + F(1, 10**50))
        self.assertEqual(tiny["passes"], [True, False, True])

    def test_effective_key_is_shared_across_repeated_probes(self):
        tree = _tree(True)
        # Flip all 32 sources iff the two caches disagree at all four sites.
        for leaf, tape in enumerate(product((0, 1), repeat=8)):
            tree["flip"][leaf] = all(tape[i] != tape[i + 1] for i in range(0, 8, 2))
        # A disagreement in the first pair changes the requested key thereafter.
        for node in range(8, 256):
            if tree["action"][node]:
                prefix = bin(node)[3:]
                tree["key"][2, node] = int(prefix[0] != prefix[1])
        hits = np.asarray(_evaluate(tree)["hits"])
        for twin, (q, e) in enumerate(((1 / 32, 12 / 32), (12 / 32, 1 / 32))):
            for copy, rho in enumerate((0, 0.5, 1)):
                a = 2 * e * (1 - e) * (1 - rho / 4)
                b = 2 * e * (1 - e) * (1 - rho)
                fixed = 0.75 * a**4 + 0.25 * b**4
                adaptive = 0.75 * a * b**3 + 0.25 * b * a**3
                for j, event in ((2, fixed), (5, adaptive)):
                    self.assertAlmostEqual(
                        hits[0, copy, twin, j], 32 * (1 - q + (2 * q - 1) * event)
                    )

    def test_invalid_trees(self):
        for field, index, value in (
            ("action", 1, 2),
            ("key", (1, 1), 0),
            ("key", (0, 2), 1),
            ("key", (2, 2), -1),
        ):
            tree = _tree(True)
            tree[field][index] = value
            with self.assertRaises(ValueError):
                _evaluate(tree)
        tree = _tree(True)
        tree["flip"] = tree["flip"].astype(np.int8)
        with self.assertRaises(ValueError):
            _evaluate(tree)
