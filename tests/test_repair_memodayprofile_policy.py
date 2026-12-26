"""Check timing parity, measurement scope, and independent recount on fake data."""

import unittest

import numpy as np
import rtm_repair_memodayprofile_data as data
from rtm_repair_memodayprofile_policy import audit
from rtm_repair_memodayprofile_stats import summarize
from rtm_repair_memodayprofile_verify import verify


def fixture():
    rng = np.random.default_rng(854601)
    marked = np.arange(256) % 128
    ref = np.arange(4 * 256 * 32).reshape(4, 256, 32) % 7
    raw = {}
    panel = {}
    for batch, n in ((1, 128), (8, 32)):
        b = str(batch)
        p = panel["p" + b] = rng.permutation(n * batch)
        o = panel["o" + b] = rng.permutation(np.arange(n * batch) % 32)
        idx = np.arange(n * batch)
        if batch == 8:
            idx = idx[::-1]
        raw["p" + b] = p = p[idx].reshape(n, batch)
        raw["o" + b] = o = o[idx].reshape(n, batch)
        for prefix in ("full", "cached"):
            setting = prefix + b
            raw[setting + "Pred"] = ref[:, p, o].transpose(1, 0, 2).copy()
            raw[setting + "Calls"] = np.array(
                2 * (n + 4) * 4 * batch if prefix == "full" else 0
            )
            raw[setting + "CacheBytes"] = np.array(
                0 if prefix == "full" else n * batch * 1024
            )
            rows = raw[setting] = np.ones((n, 4, 4))
            rows[:, :, 0] += np.arange(n)[:, None] % 7 + np.arange(4)[None, :]
    return raw, panel, ref, marked


class ProfileAuditTest(unittest.TestCase):
    def test_complete_rotation(self):
        plan = data.schedule(np.random.default_rng(19), 128)
        blocks = plan.reshape(32, 4, 4)
        for axis in (1, 2):
            np.testing.assert_array_equal(
                np.sort(blocks, axis=axis),
                np.broadcast_to(
                    np.arange(4).reshape((1, 4, 1) if axis == 1 else (1, 1, 4)),
                    blocks.shape,
                ),
            )

    def test_scores_and_recount(self):
        raw, panel, ref, marked = fixture()
        counts, valid = audit(panel, raw, ref)
        self.assertTrue(valid.all())
        replay = verify(raw, ref, ref[0], marked)
        np.testing.assert_array_equal(counts, replay["matches"])
        for k, v in summarize(raw).items():
            np.testing.assert_allclose(v, replay[k], atol=1e-11)
        np.testing.assert_array_equal(
            replay["cacheMatches"], np.repeat([[128], [256]], 4, axis=1)
        )
        raw["full1Pred"][0, 1, 0] = 7
        counts, valid = audit(panel, raw, ref)
        self.assertFalse(valid[0, 1])
        self.assertEqual(counts[0, 1], 127)
        self.assertEqual(valid.sum(), 15)

    def test_omission_and_reuse(self):
        raw, panel, ref, marked = fixture()
        raw["p8"][0, 0] = raw["p8"][1, 0]
        with self.assertRaises(AssertionError):
            audit(panel, raw, ref)
        raw, panel, ref, marked = fixture()
        raw["cached1Calls"] = np.array(2)
        with self.assertRaises(AssertionError):
            verify(raw, ref, ref[0], marked)
        raw["full1CacheBytes"] = np.array(8192)
        with self.assertRaises(ValueError):
            audit(panel, raw, ref)
