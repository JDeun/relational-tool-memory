"""Enumerate the feasible action subsets, including ties, without archived outcomes."""

import unittest

import numpy as np
import rtm_trust_receipt_scope_limit as study


class TestCeiling(unittest.TestCase):
    def test_membership_and_minimum(self):
        rng = np.random.default_rng(1492)
        c = rng.integers(5, size=(37, 7, 2)) / 4
        acts = {
            k: np.stack(
                (
                    rng.integers(7 if k == "off" else 1, size=len(c)),
                    rng.integers(2, size=len(c)),
                ),
                1,
            )
            for k in ("scope", "off", "scope_off")
        }
        out = study.options(c, acts)
        for i, arr in enumerate(c):
            s, d, a = [
                int(2 * acts[k][i, 0] + acts[k][i, 1])
                for k in ("scope", "off", "scope_off")
            ]
            legal = {
                "scopeOrDisabled": [s, a],
                "scopeOrWait": [s, d],
                "immediate": [0, 1],
                "eitherOrWait": [0, 1, d],
                "timingOnly": list(range(d % 2, 14, 2)),
                "bothFree": list(range(14)),
            }
            self.assertEqual(set(out), set(legal))
            for k, allowed in legal.items():
                self.assertIn(out[k][i], allowed)
                flat = arr.ravel()
                self.assertEqual(flat[out[k][i]], min(flat[j] for j in allowed))
