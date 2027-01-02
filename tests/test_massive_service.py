"""Small, disjoint in-memory calibration fixtures only."""

import json
import unittest
from unittest.mock import patch

import massive_service as service


class ServiceTest(unittest.TestCase):
    def test_identical_history_distinct_interventions(self):
        observations = []
        for cause in service.CAUSES:
            local = service.Service(3, 0)
            fact = local.change(cause, True)
            proxy = local.probe(1)
            self.assertEqual((proxy.space, proxy.function), (0, 2))
            self.assertEqual(local.probe(2).function, 1)
            observations.append((local.initial, fact, proxy))
            # A different function in A responds opposite to the same function in B.
            a = service.direct(fact, proxy, 0, 1)
            b = service.direct(fact, proxy, 1, 0)
            self.assertEqual(a, 1 - b)
            self.assertTrue(local.execute(0, 1, a))
            self.assertFalse(local.execute(0, 1, b))
            self.assertTrue(local.execute(1, 0, b))
            self.assertFalse(local.execute(1, 0, a))
            self.assertEqual(local.entries, [0] * 6)
            self.assertTrue(local.execute(1, 1, 0))
            self.assertFalse(local.execute(1, 1, 1))
        self.assertEqual(observations[0][:2], observations[1][:2])
        self.assertNotEqual(observations[0][2].wire, observations[1][2].wire)

    def test_revocation_and_reapplication(self):
        local = service.Service(3, 2)
        first = local.change("function", True)
        original = local.routes.copy()
        stale = local.probe(0)
        new = local.change("function", False)
        with self.assertRaises(AssertionError):
            service.direct(new, stale, 1, 2)
        self.assertFalse(local.execute(1, 2, first.wire))
        self.assertTrue(local.execute(1, 2, service.direct(new, local.probe(0), 1, 2)))
        self.assertEqual(local.routes, [0] * 6)
        final = local.change("function", True)
        self.assertEqual(local.routes, original)
        self.assertNotEqual(first.revision, final.revision)
        self.assertTrue(
            local.execute(1, 2, service.direct(final, local.probe(0), 1, 2))
        )

    @patch.object(service, "SEED", 472201002)
    def test_small_balanced_trace(self):
        result = service._run(3)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["cases"], 36)
        self.assertEqual(result["trials"], 108)
        self.assertEqual(result["training"]["seed"], 472201002)
        methods = result["methods"]
        self.assertEqual(methods["direct"]["correct"], 108)
        self.assertEqual(methods["no_probe"]["probes"], 0)
        self.assertEqual(methods["stale"]["probes"], 36)
        self.assertEqual(methods["stale"]["stale_reused"], 72)
        for k, method in methods.items():
            self.assertEqual(method["unrelated_mutations"], 0)
            self.assertEqual(method["total"], 108)
            self.assertEqual(method["all_three"], method["per_function_all_three"] * 3)
            for i, phase in enumerate(service.PHASES):
                m = method["phase"][phase]
                masks = [
                    int(t["steps"][i]["accepted"][k], 16) for t in result["receipts"]
                ]
                self.assertEqual(sum(mask.bit_count() for mask in masks), m["correct"])
                for fn in range(3):
                    bitmasks = (1 << fn) | (1 << (3 + fn))
                    hits = sum((mask & bitmasks).bit_count() for mask in masks)
                    self.assertEqual(hits, m["per_function_correct"])
                self.assertEqual(m["per_function_total"], 12)
        self.assertLess(methods["no_probe"]["correct"], 108)
        self.assertLess(methods["copy"]["correct"], 108)
        self.assertLess(methods["adopt"]["correct"], 108)
        self.assertLess(methods["ignore"]["correct"], 108)


if __name__ == "__main__":
    unittest.main()
