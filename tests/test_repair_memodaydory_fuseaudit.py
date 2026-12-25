"""Paired sign-set limits and minimal witnesses on hand-built panels."""

import unittest

import numpy as np
from rtm_repair_memodaydory_fuseaudit import bitmask, certificate, limits
from rtm_repair_memodaydory_fusegrid import families
from rtm_repair_memodaydory_fusegrid_check import verify, witness


class SignLimit(unittest.TestCase):
    def test_partial_can_help_some_but_not_complete_pairs(self):
        scores = np.array([[8, -8], [7, 1], [2, 2]], np.float32)
        target = bitmask(np.array([[True, True], [True, True], [False, False]]))
        table = families(scores)
        self.assertTrue(verify(scores, table))
        for key in ("plain", "mean"):
            self.assertEqual(limits(table[key], target, 3), (4, 2))
        self.assertEqual(limits(table["joint"], target, 3), (5, 2))
        self.assertEqual(
            certificate(table["joint"], target, 3), witness(scores, target)
        )

    def test_independent_integer_audit(self):
        rng = np.random.default_rng(129)
        for n in (1, 2, 4, 8):
            x = rng.normal(size=(n, 2)).astype(np.float32)
            table = families(x)
            self.assertTrue(verify(x, table))
            targets = [0, (1 << (2 * n)) - 1, int(rng.integers(1 << (2 * n)))]
            for k in targets:
                self.assertEqual(certificate(table["joint"], k, n), witness(x, k))
                for masks in table.values():
                    costs = [
                        [bool((k ^ m) & (1 << j)) for j in range(2 * n)] for m in masks
                    ]
                    good = ~np.array(costs).reshape(-1, n, 2)
                    self.assertEqual(
                        limits(masks, k, n),
                        (int(good.sum((1, 2)).max()), int(good.all(-1).sum(-1).max())),
                    )

    def test_equal_pair_certificates(self):
        x = np.zeros((2, 2), np.float32)
        masks = families(x)["joint"]
        self.assertEqual(certificate(masks, 3, 2), (0, 2))
        self.assertEqual(certificate(masks, 0, 2), ())
        self.assertEqual(limits(masks, 5, 2), (2, 0))
