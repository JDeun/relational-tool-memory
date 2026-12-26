"""End-to-end checks on synthetic local validators with both arrival orders."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memostill_score as s
import rtm_repair_memostillprobe_score as diagnosis
from rtm_repair_memopair_observe import ask
from test_repair_memostillprobe_replay import fixture


class Validation(unittest.TestCase):
    def test_reply_routing(self):
        catalog, gate, _, policy, truth, answers = fixture(91505)
        permutation = truth["group"] * 8 + (truth["rule"] ^ 1)
        y, bits = s.p.simulate(truth["group"], truth["rule"] ^ 1)
        v = {
            "bits": np.concatenate([bits[:128], bits]),
            "language": np.r_[np.zeros(128, int), truth["group"] // 16],
        }
        catalog["states"] = s.p.states(bits)
        eq = np.testing.assert_array_equal
        eq(catalog["states"], gate["states"])
        eq(catalog["support"], np.isin((y[:, None] != s.h.table()).sum(-1), [1, 3]))
        resolved = np.where(
            catalog["support"][:, None, None, :]
            & catalog["agree"][:, :, None, :]
            & (
                s.h.table().T[catalog["probes"][:, :, 1]][:, :, None, :]
                == np.arange(2)[None, None, :, None]
            ),
            1,
            0,
        )
        catalog["resolved"] = resolved.argmax(-1)
        catalog["follow"] = catalog["probes"][:, :, 1]
        rows = np.arange(256) % 128
        src = {
            "group": rows // 8,
            "kind": rows % 8,
            "lane": rows % 2,
            "transport": rows // 64,
        }
        calls = []

        def validator(kind, receipt, transport, lane):
            calls.append((kind, transport, lane))
            a, b, c, d, q = map(int, receipt)
            return ((q, a ^ b, c ^ d, int((a ^ b) == (c ^ d)))[kind // 2]) ^ (kind % 2)

        def stub(*args):
            return ask(*args, caller=validator)

        with patch.object(s.p, "order", return_value=permutation):
            z = s.observe(src, v, catalog, stub)
        self.assertEqual(len(calls), 512)
        for k in ("target", "group", "rule", "reply", "keep"):
            eq(z[k], truth[k])
        eq(z["transport"], z["group"] // 16)
        eq(z["lane"], (truth["rule"] ^ 1) % 2)
        eq(diagnosis.observe(v, z, catalog, stub), answers)
        self.assertEqual(len(calls), 1280)
        for j in range(2):
            eq(
                diagnosis.evaluate(policy, z, answers, j)["success"][:, :, 4],
                diagnosis.evaluate(policy, z, 1 - answers, j)["success"][:, :, 4],
            )
