"""Small independent checks without CSV trials or production experiment seeds."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_probe_audit as audit
import rtm_repair_memodaydory_probe_run as run


def dummy(state, required, interaction=False):
    if interaction and required == 17:
        return 0
    return int((state & required) == required)


class ProbeAudit(unittest.TestCase):
    def test_commitments_and_replay(self):
        with (
            TemporaryDirectory() as tmp,
            patch.multiple(run, TRAIN=(443,), TEST=((692,), (615,)), N=12, call=dummy),
            redirect_stdout(StringIO()),
        ):
            path = Path(tmp) / "toy"
            with self.assertRaises(ValueError):
                run.collect("choices", path, [])
            seals = []
            for name in run.STAGES:
                run.collect(name, path, seals)
                seals.append(run.io.sha(path / (name + ".json")))
            with self.assertRaises(ValueError):
                run.load(path, [*seals[:2], "0" * 64])
            m, c, t = run.load(path, seals)
            replay = run.choices(m)
            audit.replay(c, replay)
            metrics = audit.confirm(m, c, t)
            self.assertEqual(metrics["base"][0]["environments"], 12)
            self.assertEqual(metrics["shift"][0]["scores"]["allFive"]["score"], 1.0)
            c["traces"][0, 0, 0, 0, 0, 1] ^= 1
            with self.assertRaises(ValueError):
                audit.confirm(m, c, t)
            with self.assertRaises(ValueError):
                audit.replay(c, replay)
            p = m["singles"]
            w = run.policy.frequency(p, m["history"][0, 2])
            res = tuple(m[k][0, 2] for k in ("trees", "leaves", "prior"))
            audit.verify_policy(p, run.relation(m["doublets"]), w, res)

    def test_paired_bound(self):
        a = np.zeros((3, 5), dtype=np.int8)
        b = a.copy()
        b[:, 3] = 1
        bits = np.zeros((3, 1, 5), dtype=np.int8)
        bits[:, 0, 3] = [0, -1, 1]
        result = audit.paired_limit(a, b, bits)
        self.assertEqual(result["differentBits"], 3)
        self.assertEqual(result["pairedAccuracyCeiling"], 0.9)
        self.assertEqual(result["abstainedOnChanged"], 1)
        b[1, 0] = 1
        with self.assertRaises(ValueError):
            audit.paired_limit(a, b, bits)

    def test_statistics(self):
        past = np.zeros((2, 5), dtype=np.int8)
        truth = past.copy()
        truth[:, 0] = 1
        bits = np.zeros((2, len(run.policy.ARMS), 5), dtype=np.int8)
        bits[:, 0, :] = truth
        bits[0, 0, 2] = -1
        bits[:, -1, :] = -1
        r = audit.evaluate(bits, truth, past, truth)
        self.assertEqual(r["gained"], 2)
        self.assertEqual(r["scores"]["adaptive"]["accuracy"], 1.0)
        self.assertEqual(r["scores"]["adaptive"]["score"], 0.95)
        self.assertEqual(r["scores"]["abstain"]["score"], 0.5)
        self.assertIsNone(r["scores"]["abstain"]["accuracy"])
        self.assertAlmostEqual(r["paired"]["old"]["delta"], 0.15)
        self.assertAlmostEqual(r["paired"]["old"]["low"], 0.15 - 1.96 * 0.05)

    def test_no_combined_queries(self):
        hist = [[(i >> k) & 1 for k in range(5)] for i in range(32)]
        p = np.asarray(hist)
        y = np.roll(p, 1, axis=0)
        plans, l, prior = run.policy.learn(p, y, np.ones(32, dtype=int))
        mem = {
            "trees": plans[None, None],
            "leaves": l[None, None],
            "prior": prior[None, None],
            "doublets": np.zeros((1, 5, 2), dtype=int),
        }
        with patch.object(run, "call", side_effect=dummy) as f:
            trace, _, _, n = run.experiment(0, 22, mem, 0)
        self.assertEqual(n, f.call_count)
        self.assertEqual(n, len(set(trace[:, :, 0].flat)))
        self.assertTrue(all(x.args[1] in {1, 2, 4, 8, 16} for x in f.call_args_list))
