"""R827–830. Ensure fresh namespaces, coherent ordering, and block-level resampling."""

import json
import unittest

import numpy as np
import rtm_pair_replication_audit as audit


class Replication(unittest.TestCase):
    def test_strata(self):
        blocks = np.repeat(np.arange(4)[:, None], 4, axis=1)
        self.assertEqual(audit.bootstrap(blocks), [1.5, 1.5])
        varied = blocks + np.arange(4)[None, :]
        low, high = audit.bootstrap(varied)
        self.assertLess(low, 3)
        self.assertGreater(high, 3)
        self.assertEqual([low, high], audit.bootstrap(varied))

    def test_context(self):
        rep = audit.rep
        saved = rep.trial.SPLITS, rep.trial.fixture, rep.trial.FIXTURES, rep.protocol.probe
        seen = set()
        for v, family in rep.families.items():
            with family.fresh_domains():
                base = [rep.trial.FIXTURES[n] for n in rep.base.study.RUNS]
            with rep.activate(v):
                self.assertEqual(rep.protocol.probe.RUNS, (v,))
                self.assertTrue(seen.isdisjoint(rep.trial.SPLITS))
                seen.update(rep.trial.SPLITS)
                self.assertEqual(base, [rep.trial.FIXTURES[n] for n in rep.base.study.RUNS])
                self.assertIn("rtm_pair_replication.py", rep.protocol.sources())
                with rep.protocol.probe.fresh_domains():
                    self.assertEqual(rep.trial.SPLITS, (f"repeat{v}a", f"repeat{v}b"))
            self.assertEqual(saved, (rep.trial.SPLITS, rep.trial.fixture, rep.trial.FIXTURES, rep.protocol.probe))

    def test_aggregate(self):
        report = json.loads((audit.ROOT / "rtm-autoresearch-825-probe.json").read_bytes())
        for key in (audit.DIRECT, *audit.study.fit.lm.infer.MODELS):
            v = audit.summarize([report] * 4, key)
            old = report["direct"] if key == audit.DIRECT else report["models"][key]
            self.assertEqual(old["gains"], v["gain"])
            self.assertAlmostEqual(np.mean(v["byFamily"]), v["gain"][v["reference"]])
