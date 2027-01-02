"""Exercise the paired decisions without observing any evaluation target."""

import unittest

import numpy as np
import rtm_repair_memodiscount_data as p
from rtm_repair_memoauditwhich_check import check as verify_priority
from rtm_repair_memoauditwhich_metrics import metrics as priority
from rtm_repair_memoauditwhich_policy import prepare
from rtm_repair_memoauditwhich_replay import replay as previous
from rtm_repair_memoauditwhich_score import inspect_record, paths
from rtm_repair_memodiscount_check import check
from rtm_repair_memodiscount_metrics import corruption, metrics
from rtm_repair_memodiscount_stale import altered
from rtm_repair_memohardpass_check import check as verify_forced
from rtm_repair_memohardpass_metrics import metrics as forced
from rtm_repair_memohardpass_policy import conditions
from rtm_repair_memostaleone_check import check as verify_stale
from rtm_repair_memostaleone_policy import controls
from rtm_repair_memostaleone_replay import replay
from test_repair_memostaleone_replay import fixture


class Combined(unittest.TestCase):
    def test_randomized_state_space(self):
        a, b, c, d, q = p.states().transpose(2, 0, 1)
        np.testing.assert_array_equal(
            np.sort(4 * q + 2 * (a ^ b) + (c ^ d)), np.tile(np.arange(8), (128, 1))
        )
        self.assertTrue(np.all(a.min(0) != a.max(0)))
        self.assertTrue(np.all(c.min(0) != c.max(0)))

    def test_shared_corrupted_input_and_held_diagnostic(self):
        emb, bits, train, choice = fixture()
        ix, peak = altered(emb, bits, train)
        m = controls(emb, bits, train, choice, ix)
        z = replay(emb, bits, train, choice)
        eq = np.testing.assert_array_equal
        eq(ix, z["index"])
        np.testing.assert_allclose(peak, z["peak"], rtol=0, atol=1e-11)
        np.testing.assert_allclose(m, z["direct"], rtol=0, atol=1e-10)
        eq(m > 0, z["direct"] > 0)
        gap, stored, orig, bad = prepare(
            {"bits": bits, "train": train}, emb, ix, choice
        )
        y = previous(emb, bits, train, choice)
        eq(y["index"], ix)
        eq(y["stored"], np.stack((stored, ~stored)))
        eq(y["past"], np.stack((orig, bad)))
        np.testing.assert_allclose(y["gap"], gap, atol=1e-11, rtol=0)

    def test_comparisons(self):
        rng = np.random.default_rng(8254)

        def actions(n):
            return rng.random((2, 128, 8, n)) > 0.4

        bits = rng.integers(2, size=(128, 8))
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 1] = False
        group = rng.permutation(128) % 16
        good = np.ones(2, bool)
        a = actions(35)
        a[:, :80, :, 0] = bits[:80]
        args = a, bits, keep, group, good, good
        check(*args, metrics(*args))
        alt = a[..., :30]
        args = alt, bits, keep, group, good
        verify_stale(*args, corruption(*args))

        def branches(n):
            return np.stack((actions(n), actions(n)), axis=2)

        h = {"extra": branches(5), "actions": branches(33), "topRule": branches(14)}
        s = {"actions": branches(30)}
        x = conditions(h, s)
        args = x[:, :, :, 1], bits, keep, group
        verify_forced(*args, forced(*args))

    def test_one_observation_per_policy(self):
        rng = np.random.default_rng(8266)
        _, bits, train, choice = fixture()
        data = {
            "bits": bits,
            "kind": np.arange(128) % 8,
            "lane": np.zeros(128, int),
            "transport": np.zeros(128, int),
        }
        h = {
            "audit": rng.random((2, 128)) > 0.5,
            "past": rng.random((2, 2, 128, 8, 26)) > 0.5,
            "current": rng.random((2, 2, 128, 2, 8, 26)) > 0.5,
            "stored": rng.random((2, 2, 128)) > 0.5,
            "choice": np.stack((choice, 7 - choice)),
            "index": np.tile(np.arange(128), (2, 1)),
        }

        def canonical(_kind, receipt, _transport, _lane):
            a, b, c, d, q = map(int, receipt)
            return 4 * q + 2 * (a ^ b) + (c ^ d)

        np.testing.assert_array_equal(inspect_record(data, h, canonical), h["choice"])
        curr, old = rng.integers(2, size=(2, 2, 128))
        a = paths(h, curr, old)
        mask = h["audit"]
        for m in (0, 1):
            np.testing.assert_array_equal(
                a[m][mask][:, :, 0], paths(h, 1 - curr, old)[m][mask][:, :, 0]
            )
            np.testing.assert_array_equal(
                a[m][~mask][:, :, 0], paths(h, curr, 1 - old)[m][~mask][:, :, 0]
            )
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 2] = False
        args = a, train, keep, rng.permutation(128) % 16
        verify_priority(*args, priority(*args))
