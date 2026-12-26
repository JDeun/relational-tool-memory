"""R8020. Positional formula identity and source ordering, without scores."""

import ast
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memowitnessoverlap_index as index
from rtm_repair_memowitnessoverlap_index import canonicalize


class FormulaOverlap(unittest.TestCase):
    def test_parameters_only(self):
        node = ast.parse("lambda width, a, b: min(width, a) - 2", mode="eval").body
        original = ast.dump(node)
        key = canonicalize(node)
        self.assertEqual(ast.dump(node), original)
        self.assertEqual(key, canonicalize("lambda x, y, z: (min(x,y)-2)"))
        for other in (
            "lambda x, y: min(x,y)-2",
            "lambda x, y, z: min(y,x)-2",
            "lambda x, y, z: min(x,z)-2",
            "lambda x, y, z: min(x,y)-3",
            "lambda x, y, z: max(x,y)-2",
            "lambda x, y, z: min(x,y-2)",
        ):
            self.assertNotEqual(key, canonicalize(other))
        self.assertEqual(
            canonicalize("lambda *x: sum(x)"), canonicalize("lambda *a: sum(a)")
        )
        self.assertNotEqual(
            canonicalize("lambda *x: sum(x)"), canonicalize("lambda x: sum(x)")
        )

    def test_unsupported_binding(self):
        for expression in ("lambda x=5: x", "lambda x: sum(x for x in x)"):
            with self.assertRaises(ValueError):
                canonicalize(expression)
        for expression in ("x + 3", "lambda x: lambda y: x + y"):
            with self.assertRaises(TypeError):
                canonicalize(expression)

    def test_membership_ignores_slot_and_excludes_self(self):
        def panel(run):
            pair = {7822: ("a", "b"), 7981: ("c", "d")}.get(run, ("e", "f"))
            if run == 8002:
                return [("b", "c"), ("new", "a")] * 32
            return [pair] * 64

        with patch.object(index, "_panel", panel):
            d = index.indicators()
        np.testing.assert_array_equal(d["train"], [[True, False], [False, True]] * 32)
        np.testing.assert_array_equal(d["prior"], [[True, True], [False, True]] * 32)

    def test_source_panels(self):
        d = index.indicators()
        self.assertEqual(set(d), {"train", "prior"})
        for key, total, tools in (("train", 17, 14), ("prior", 59, 43)):
            mask = d[key]
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, (64, 2))
            self.assertEqual(mask.sum(), total)
            self.assertEqual(mask.any(1).sum(), tools)
        self.assertFalse((d["train"] & ~d["prior"]).any())
        np.testing.assert_array_equal(np.flatnonzero(d["train"].all(1)), [1, 48, 62])
        held, train = index._panel(8002), index._panel(7822)
        for i, j in ((1, 36), (48, 40), (62, 21)):
            self.assertEqual(held[i], train[j])
