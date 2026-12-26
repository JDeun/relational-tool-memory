"""Topology and matched no-write requirements for the Gemma placement diagnostic."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_prefix_reach as reach
import rtm_prefix_reach_plan as gate


def layer(share):
    a = SimpleNamespace(is_kv_shared_layer=share)
    if not share:
        a.k_proj = object()
    return SimpleNamespace(self_attn=a)


def outputs():
    rng = np.random.default_rng(5883)
    x = rng.normal(size=(224, 2))
    return {
        k: np.arange(3)
        for k in (
            "lengths",
            "tokens",
            "counts",
            "recordIds",
            "recordLengths",
            "recordTokens",
            "links",
            "value",
        )
    } | {"logits": np.stack([x, x, x])}


class Reach(unittest.TestCase):
    def test_final_projection(self):
        layers = [layer(i >= 15) for i in range(35)]
        self.assertEqual(reach.topology(layers)[0], 14)
        with self.assertRaises(ValueError):
            reach.topology(layers[1:])
        layers[19].self_attn.k_proj = object()
        with self.assertRaises(ValueError):
            reach.topology(layers)

    def test_maximum_abs_change_for_each_orientation(self):
        old, v = outputs(), outputs()
        v["logits"][0, :4, 0] -= 0.0002
        v["logits"][0, :8, 1] += 0.00005
        v["logits"][2, -1, 1] += 0.0003
        a = gate.compare(old, v)
        np.testing.assert_array_equal(a["above"], [4, 1])
        self.assertAlmostEqual(a["peak"].max(), 0.0003)

    def test_mismatch_and_non_silent_predecessor(self):
        old = outputs()
        for k in old:
            v = outputs()
            v[k] += 1
            with self.assertRaises(AssertionError):
                gate.compare(old, v)
        old["logits"][0, 0, 0] += 0.02
        with self.assertRaises(ValueError):
            gate.compare(old, outputs())
