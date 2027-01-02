"""The allocation inspects a counterfactual state, never its answer."""

import unittest

import numpy as np
import rtm_repair_memostillbudget_policy as b
import rtm_repair_memostillbudget_score as s
import rtm_repair_memostillhint_policy as p
import rtm_repair_memostillhint_score as c
import rtm_repair_memostillhint_verify as v
from test_repair_memostillprobe_replay import fixture


class Priority(unittest.TestCase):
    def test_both_reply_branches(self):
        catalog, gate, _, _, z, _ = fixture(838)
        rng = np.random.default_rng(532)
        r = p.table()
        gate["one"] = catalog["agree"] & catalog["support"][:, None]
        gate["resolved"] = np.where(
            (
                r[gate["slot"][0, :, :, :2], catalog["probes"][:, :, 1, None]] == 0
            ).argmax(-1)[..., None]
            == np.arange(2),
            gate["slot"][0, :, :, 0, None],
            gate["slot"][0, :, :, 1, None],
        )
        gate["actions"] = np.repeat(gate["writes"][:, :, :, 0, :, None], 10, axis=-1)
        z["second"] = r[z["rule"], catalog["probes"][np.arange(256), z["reply"], 1]]
        x = {
            k: rng.normal(size=(256, 8, 2)).astype("f")
            for k in ("testBase", "soft0", "soft1", "best0", "best1")
        }
        prior = p.h.stack([b.freeze(gate, j) for j in (0, 1)])
        prior_score = p.h.stack([s.evaluate(prior, z, j) for j in (0, 1)])
        frozen = p.h.stack([p.freeze(gate, prior, x, j) for j in (0, 1)])
        stats = p.h.stack([c.evaluate(frozen, z, prior_score, j) for j in (0, 1)])
        v.verify(gate, frozen, z, prior_score, stats, x, 0)
        changed = dict(z, second=1 - z["second"])
        before = stats["selected"][0]
        after = c.evaluate(frozen, changed, prior_score, 0)["selected"]
        np.testing.assert_array_equal(before, after)
        frozen["gap"][0, 0, 1 - z["reply"][0], 2] += 1
        with self.assertRaises(AssertionError):
            v.verify(gate, frozen, z, prior_score, stats, x, 0)
