"""Generator balance, separation, hidden assignment and source reuse checks."""

import unittest

import rtm_trust_shift_layout as layout


class Assignment(unittest.TestCase):
    def test_pairing(self):
        flags = [[True, False] * 8] * 16
        entries = [
            {"version": v, "odds": [[j] for j in range(16)]} for v in range(1381, 1397)
        ]
        sources = set()
        for v in (*range(1412, 1420), *range(1428, 1436)):
            u, a, b = layout.rates(v)
            other, prior, second = layout.rates(v + 8)
            self.assertEqual((u, a, 8 - b), (other, prior, second))
            self.assertEqual({a, 8 - a}, {b, second})
            sources.add(u)
            h = layout.history(v, entries, flags)
            self.assertEqual(h, layout.history(v + 8, entries, flags))
            self.assertEqual(len(set(h["logs"])), 8)
            if (v - 1412) % 16 < 4:
                c = layout.rates(v + 4)[1]
                self.assertEqual({min(a, 8 - a), min(c, 8 - c)}, {1, 3})
        self.assertEqual(sources, set(range(1381, 1397)))

    def test_disjoint(self):
        for v in layout.fresh.VERSIONS:
            with layout.fresh.active(v):
                self.check_layout(v)

    def check_layout(self, v):
        for run in (795, 796):
            used = []
            for role in layout.ROLES:
                users, donors = layout.partition(v, run, role)
                used += users + donors
                for split in layout.fresh.provider.SPLITS:
                    rows = layout.layout(v, run, split, role)
                    self.assertEqual([a for a, _, _ in rows], users)
                    self.assertEqual(
                        len(
                            {(j, i) for _, pair, _ in rows for i, j in enumerate(pair)}
                        ),
                        4,
                    )
                    for a, pair, k in rows:
                        self.assertIn(k, (0, 1))
                        self.assertTrue(set(pair) <= {a, *donors})
            self.assertEqual(sorted(used), list(range(8)))

    def test_active_namespace(self):
        for v in (1412, 1429):
            with layout.fresh.active(v):
                splits = layout.fresh.provider.SPLITS
                self.assertTrue(all(str(v) in s for s in splits))
                data = {
                    "groups": {
                        str(n): [
                            {"split": s, "group": i} for s in splits for i in range(8)
                        ]
                        for n in (795, 796)
                    }
                }
                for role in layout.ROLES:
                    rows = list(layout.assigned(v, data, role))
                    self.assertEqual(len(rows), 8)
                    self.assertEqual({r[0]["split"] for r in rows}, set(splits))
