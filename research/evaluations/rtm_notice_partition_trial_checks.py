"""Confirm the held grouping is used by the diagnostic reference only."""

import unittest

import numpy as np
import rtm_notice_partition_trial as study


class HeldPairs(unittest.TestCase):
    def test_correct_pairing(self):
        order, swap, u, relative, rates = study.assignments()
        idx = study.correct_partition(rates["mixed"])
        self.assertEqual(set(idx), {1, 2, 3})
        for i, name in enumerate(study.partition.PARTITIONS):
            if i not in (1, 2, 3):
                continue
            a, b = study.partition.PARTITIONS[name]
            rows = rates["mixed"][idx == i, 0]
            self.assertTrue(np.all(rows[:, a[0]] == rows[:, a[1]]))
            self.assertTrue(np.all(rows[:, b[0]] == rows[:, b[1]]))
            self.assertTrue(np.all(rows[:, a[0]] != rows[:, b[0]]))
        for v in (order, u, relative, rates["mixed"], rates["shuffled"]):
            np.testing.assert_array_equal(v[:512], v[512:])
        np.testing.assert_array_equal(swap[:512], ~swap[512:])
        np.testing.assert_array_equal((rates["shuffled"] > 0.5).sum(-1), np.full((1024, 8), 2))

    def test_domains_disjoint(self):
        p = study.partition.run
        with p.fresh_domains():
            p.trial.select_fixture(795)
            past = p.trial.scope_name(p.SPLITS[0], 0)
            before = p.trial.fixture.tools
        with study.fresh_domains():
            study.trial.select_fixture(795)
            current = study.trial.scope_name(study.SPLITS[0], 0)
            self.assertNotEqual(before, study.trial.fixture.tools)
        self.assertNotEqual(current, past)

    def test_no_current_selection(self):
        rng = np.random.default_rng(80602)
        x = rng.random((16, 8, 4, 8))
        end = rng.random(x.shape[:-1])
        pred, h = study.partition.model(x, end)
        x[:, 5:] = 1 - x[:, 5:]
        _, k = study.partition.model(x, end)
        np.testing.assert_array_equal(h, k)
        combined = sum(h[..., i, None, None] * pred[group] for i, group in enumerate(study.partition.PARTITIONS))
        np.testing.assert_array_equal(pred["learned"], combined)


if __name__ == "__main__":
    unittest.main()
