import unittest

import numpy as np
from rtm_repair_memoauditroute_score import score
from rtm_repair_memoauditroute_verify import original, p, rebuild
from test_repair_memodispute_policy import synthetic


class Check(unittest.TestCase):
    def test_margins(self):
        d, x, _ = synthetic()
        np.testing.assert_equal(original(d, x["emb"]), p.before(d, x))

    def test_sequence(self):
        rng = np.random.default_rng(109)
        events = [p.world(i) for i in range(2)]
        estimates, gates = zip(*(p.filter_source(v[0]) for v in events), strict=True)
        h = {
            "audit": np.stack([v[0] for v in events]),
            "order": np.stack([v[1] for v in events]),
            "gate": np.stack(gates),
            "expected": np.stack(estimates),
            "actions": rng.integers(2, size=(2, 128, 3, 8, 26)).astype(bool),
        }
        z = {
            "keep": np.tile(np.arange(8) > 0, (2, 128, 1)),
            "target": rng.integers(2, size=(128, 8)),
            "reply": rng.integers(2, size=(2, 128)),
            "group": np.arange(128) % 16,
        }
        rows = [score(h, z, s) for s in (0, 1)]
        results = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
        for s in range(2):
            rebuild(s, h, z, results)
        h["gate"][1, 0, 0, 1] = 0
        with self.assertRaises(AssertionError):
            rebuild(1, h, z, results)
