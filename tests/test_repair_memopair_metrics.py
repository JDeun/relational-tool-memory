"""The withheld state, unchosen reply and masks are not independent observations."""

import unittest

import numpy as np
from rtm_repair_memopair_metrics import results, select
from rtm_repair_memopair_observe import ask
from rtm_repair_memopair_verify import compare
from rtm_repair_memopairall_score import results as all_results
from rtm_repair_memopairtop_score import results as top_results


class TestObservedPaths(unittest.TestCase):
    def test_no_other_response(self):
        shape = (2, 128, 2, 8)
        a = np.zeros((*shape, 22), bool)
        b = np.zeros((*shape, 12), bool)
        a[:, :, 1] = True
        b[:, :, 0] = True
        r = np.indices((2, 128))[1] % 2
        v = r.astype(bool)
        h = {"actions": a, "past": b, "audit": v}
        x = select(h, r, r)
        self.assertTrue((x[..., 0] == v[..., None]).all())
        self.assertTrue((x[..., 22] == ~v[..., None]).all())
        self.assertFalse(x[..., 23].any())
        self.assertFalse(x[..., 35:].any())

    def test_scheduled_calls(self):
        s = np.arange(8)
        b = np.zeros((2, 8, 5), int)
        b[:, :, 4] = s // 4
        b[:, :, 1] = s // 2 % 2
        b[:, :, 3] = s % 2
        rows = np.arange(2)
        source = dict.fromkeys(["lane", "kind", "transport"], rows)
        asked = []

        def spy(k, receipt, t, l):
            asked.append((k, tuple(receipt)))
            return k

        bit, keep = ask(source, rows, b, np.array([3, 6]), spy)
        self.assertEqual(asked, [(0, tuple(b[0, 3])), (1, tuple(b[1, 6]))])
        np.testing.assert_array_equal(bit, rows)
        self.assertEqual(keep.sum(), 14)

    def test_family_and_exclusion(self):
        rng = np.random.default_rng(3)
        g = np.repeat(np.arange(16), 8)
        correct = rng.integers(2, size=(2, 128, 46)).astype(bool)
        x = np.broadcast_to(correct[:, :, None], (2, 128, 8, 46)).copy()
        x[:, :, 0] = ~x[:, :, 0]
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 0] = False
        h = {
            "restored": np.ones(2, bool),
            "general": np.ones(2, bool),
            "tie": np.ones((2, 128), int),
        }
        m = results(x, np.ones((128, 8), int), keep, g, h)
        d, ci = compare(correct, g)
        np.testing.assert_array_equal(m["counts"], correct.sum(1))
        np.testing.assert_allclose(d, m["delta"])
        np.testing.assert_allclose(ci, m["interval"])

    def test_all_pairs_and_noisy(self):
        g = np.repeat(np.arange(16), 8)
        base = {
            "target": np.zeros((128, 8), int),
            "group": g,
            "kind": np.ones(128, int),
        }
        s = (2, 28, 128)
        h = {
            "actions": np.zeros((*s, 2, 8, 2, 11), bool),
            "audit": np.zeros(s, bool),
            "pastBetter": np.ones(s, bool),
            "value": np.zeros((*s, 2)),
        }
        h["actions"][:, :, :, :, :, 1] = True
        keep = np.ones((*s, 8), bool)
        keep[:, :, :, 0] = False
        y = np.zeros(s, int)
        z = all_results(h, y, y, keep, base)
        z["reply"] = y
        self.assertEqual(z["counts"][0, :, 4].tolist(), [3584, 0, 3584, 0])
        t = {
            "best": np.zeros((*s, 2), int),
            "mass": np.ones((*s, 8)) / 8,
            "noisy": np.zeros((*s, 2, 2), int),
        }
        t["noisy"][..., 1] = 1
        a = top_results(t, base, h, z, y)
        np.testing.assert_allclose(a["noisyRate"], 0.9)
        np.testing.assert_allclose(a["delta"], [[0, 1], [0, 1]])
