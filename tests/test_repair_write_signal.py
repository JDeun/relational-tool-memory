"""Synthetic checks of the two write endpoints, with no fit or outcome archives."""

import math
import unittest
from itertools import combinations, permutations

import numpy as np
from rtm_repair_write_signal import endpoints


def fixture(pre, n=4):
    rng = np.random.default_rng(6170)
    paths = {"two": 2, "three": 3}[pre]
    edge = np.array(
        [(a, b) for k in range(1, paths + 1) for a, b in ((0, k), (k, k), (k, 0))]
    )
    order = rng.random((n, len(edge))).argsort(axis=1)
    addresses = edge[order] + np.array([-10, 20])
    signs = rng.choice([-1, 1], size=order.shape)
    report = rng.choice([-1, 1], size=order.shape)
    a = {
        pre + "_source": addresses[:, :, 0],
        pre + "_context": addresses[:, :, 1],
        pre + "_query": np.tile([-10, 20], (n, 1)),
        pre + "_report": report,
        pre + "_receipt": np.where(signs == report, "", "rejected"),
        pre + "_raw": np.where(np.arange(n) % 2, 1, -1),
    }
    z = {
        "jointMem_weight": rng.normal(size=(2, 12)).astype(np.float32),
        "jointMem_values": rng.normal(size=(2, 16)).astype(np.float32),
    }
    return a, z


def reference(row, seed, report, a, pre, z):
    def get(name):
        return a[pre + "_" + name][row]

    signs = get("report") * np.where(get("receipt") == "", 1, -1)
    weight = z["jointMem_weight"][seed].astype(float)
    values = z["jointMem_values"][seed]
    terms, mass = [], []
    for triple in permutations(range(len(signs)), 3):
        matches = []
        for axis, name in enumerate(("source", "context")):
            ids = [get("query")[axis], *(get(name)[i] for i in triple)]
            matches.extend(x == y for x, y in combinations(ids, 2))
        scale = math.exp(sum(w for w, ok in zip(weight, matches, strict=True) if ok))
        code = 8 * int(report > 0)
        for j, i in enumerate(triple):
            if signs[i] > 0:
                code += 2**j
        terms.append(scale * math.tanh(values[code]))
        mass.append(scale)
    return math.fsum(terms) / math.fsum(mass)


class WriteEndpointsTest(unittest.TestCase):
    def test_two_seeds_each_endpoint_matches_independent_scalar_loop(self):
        for pre in ("two", "three"):
            a, z = fixture(pre)
            out = endpoints(a, pre, z)
            self.assertEqual(out.dtype, np.float64)
            self.assertEqual(out.shape, (2, 4, 2, 2))
            for seed, row, side in np.ndindex(2, 4, 2):
                raw = a[pre + "_raw"][row] * (1 - 2 * side)
                ref = reference(row, seed, raw, a, pre, z)
                np.testing.assert_allclose(
                    out[seed, row, side], [raw, ref], atol=1e-13, rtol=0
                )

    def test_only_raw_is_reversed(self):
        a, z = fixture("two")
        out = endpoints(a, "two", z)
        flipped = dict(a, two_raw=-a["two_raw"])
        np.testing.assert_array_equal(endpoints(flipped, "two", z), out[:, :, ::-1])
        # Reversing a report together with what was verified preserves its meaning.
        a["two_report"] = -a["two_report"]
        a["two_receipt"] = np.where(a["two_receipt"] == "", "failed", "")
        np.testing.assert_array_equal(endpoints(a, "two", z), out)
        self.assertFalse(np.allclose(out[:, :, 0, 1], -out[:, :, 1, 1]))

    def test_large_scores_and_batch_boundaries(self):
        a, z = fixture("three", 259)
        z["jointMem_weight"] *= 1000
        out = endpoints(a, "three", z)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(np.abs(out).max(), 1 + 1e-12)
        selected = [258, 0, 256, 255]
        subset = {k: v[selected] for k, v in a.items()}
        np.testing.assert_allclose(out[:, selected], endpoints(subset, "three", z))

    def test_edge_permutation_and_id_renaming(self):
        a, z = fixture("three")
        before = endpoints(a, "three", z)
        for key in ("source", "context", "report", "receipt"):
            a["three_" + key] = a["three_" + key][:, ::-1]
        a["three_source"] += 49
        a["three_context"] -= 17
        a["three_query"] += [49, -17]
        np.testing.assert_allclose(before, endpoints(a, "three", z), rtol=0, atol=1e-13)

    def test_guard_against_training_prefix_and_malformed_inputs(self):
        a, z = fixture("two")
        with self.assertRaises(ValueError):
            endpoints({}, "train", {})
        for bad in (dict(a, two_raw=np.zeros(4)), dict(a, two_query=np.ones((4, 1)))):
            with self.assertRaises(ValueError):
                endpoints(bad, "two", z)
        for bad in (
            dict(z, jointMem_values=np.zeros(16)),
            dict(z, jointMem_weight=np.full((2, 12), np.nan)),
        ):
            with self.assertRaises(ValueError):
                endpoints(a, "two", bad)
