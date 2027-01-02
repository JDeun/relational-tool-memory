"""Exercise every possible first eight replies through the causal dispatcher."""

import unittest

import numpy as np
import rtm_repair_memodaybundle_data as d
from rtm_repair_memodaybundle_measure import authorized, build, run


class Replies:
    def __init__(self, bits):
        self.seen = []
        self.bits = bits

    def observe(self, chosen, *, fresh):
        if not fresh or not 1 <= len(chosen) <= 3:
            raise ValueError("Invalid live read")
        self.seen.append(list(chosen))
        return self.bits[chosen]


class TestBundle(unittest.TestCase):
    def test_authorize_only_unanimous_positive(self):
        v = np.full(256, 2)
        v[:4] = -1
        v[7] = 3
        v[9] = -1
        np.testing.assert_array_equal(authorized(v)[:4], [-1, -1, -1, 2])
        v[19] = 32
        with self.assertRaises(ValueError):
            authorized(v)

    def test_exact_transcripts(self):
        t = d.ninth.table.read(9128)
        plan = d.ninth.read(9134)
        g = d.demand.read(9162)["gain"]
        order = np.arange(32)
        past = np.zeros(32, int)
        weight = np.array([0.5, 4.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] * 4)
        modes = [build(t, plan, g, weight, j) for j in range(5)]
        self.assertTrue(np.any(modes[2][0][-1] >= 0))
        self.assertTrue(np.any(modes[2][0][-1] < 0))
        for i in range(256):
            for answer in (0, 1):
                values = np.full(32, answer)
                values[t["ranks"][i]] = t["bits"][i]
                pairs = []
                for j, (policy, ranks, _, _) in enumerate(modes):
                    service = Replies(values)
                    decision, sites, bits, calls = run(service, order, past, policy)
                    self.assertEqual(len(set(sites)), len(sites))
                    self.assertEqual(len(service.seen), calls)
                    self.assertEqual(len(bits), 8 + int(ranks[i] >= 0))
                    self.assertEqual(
                        calls, 3 + int(ranks[i] >= 0 and policy[-1][i // 4] < 0)
                    )
                    p = (
                        t["posterior"][i]
                        if ranks[i] < 0
                        else plan["after"][i, ranks[i], answer]
                    )
                    np.testing.assert_array_equal(decision, np.round(p, 12) > 0.5)
                    if j in (1, 2):
                        pairs.append((sites, bits, decision.tolist()))
                self.assertEqual(*pairs)
