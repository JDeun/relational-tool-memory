"""Exercise compact read policies without measuring time or loading rollout labels."""

import unittest
from collections import Counter
from itertools import permutations

import numpy as np
import rtm_repair_memodayninth_data as d
import rtm_repair_memodayreadcost_measure as m
import rtm_repair_memodayreadcost_score as s

eq = np.testing.assert_array_equal


class FakeService:
    def __init__(self, actions):
        self.actions = actions
        self.batches = []

    def observe(self, sites, fresh=False):
        if not fresh:
            raise AssertionError("All probes must use the live revision")
        self.batches.append(list(sites))
        return self.actions[self.batches[-1]].tolist()


class ReadCostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = d.table.read(9128)
        cls.plan = d.read(9134)
        cls.policies = [m.compile_policy(cls.table, cls.plan, arm) for arm in range(3)]

    def test_compact_policy_storage(self):
        for policy, expected in zip(self.policies, (1179, 2459, 2459), strict=True):
            self.assertIsInstance(policy, tuple)
            for array in policy:
                self.assertIsInstance(array, np.ndarray)
                self.assertFalse(array.dtype.hasobject)
            self.assertEqual(sum(a.nbytes for a in policy), expected)

    def test_all_prefixes_and_both_final_replies(self):
        rng = np.random.default_rng(23)
        for code in range(256):
            order = rng.permutation(32)
            past = rng.integers(2, size=32)
            first = order[self.table["ranks"][code]]
            replies = self.table["bits"][code]
            best, selective = self.plan["choice"][code, [0, 3]]
            for ninth in (0, 1):
                # The service returns absolute actions. Only the client can
                # turn these into changes by using the site-specific past.
                actions = past ^ ninth
                actions[first] = past[first] ^ replies
                for arm, rank in enumerate((-1, best, selective)):
                    with self.subTest(code=code, ninth=ninth, arm=arm):
                        db = FakeService(actions)
                        decision, sites, bits = m.run(
                            db, order, past, self.policies[arm]
                        )
                        expected = [
                            first[:3].tolist(),
                            first[3:6].tolist(),
                            first[6:].tolist(),
                        ]
                        probability = self.table["posterior"][code]
                        if rank >= 0:
                            expected.append([int(order[rank])])
                            probability = self.plan["after"][code, rank, ninth]
                        self.assertEqual(db.batches, expected)
                        self.assertEqual(
                            sites, [i for batch in expected for i in batch]
                        )
                        self.assertEqual(len(set(sites)), len(sites))
                        self.assertEqual(
                            bits, replies.tolist() + ([ninth] if rank >= 0 else [])
                        )
                        self.assertIsInstance(decision, np.ndarray)
                        self.assertEqual(decision.shape, (32,))
                        eq(decision[order], np.round(probability, 12) > 0.5)

    def test_balanced_primary_schedule(self):
        order = m.schedule()
        self.assertEqual(order.shape, (16, 4, 64, 3))
        eq(np.sort(order, axis=-1), np.broadcast_to(np.arange(3), order.shape))
        primary = Counter(map(tuple, order[:, :3].reshape(-1, 3)))
        self.assertEqual(primary, {p: 512 for p in permutations(range(3))})

    def test_selective_time_ratios(self):
        shape = (16, 4, 64, 3)
        # Vary reference times so averaging per-history ratios is detectable.
        wall = np.empty(shape, dtype=np.int64)
        cpu = np.empty_like(wall)
        wall[::2], wall[1::2] = [8000, 24000, 12000], [12000, 16000, 12000]
        cpu[::2], cpu[1::2] = [3000, 12000, 7000], [5000, 8000, 7000]
        counts = np.broadcast_to([8, 9, 8], shape).copy()
        counts[::2, :, :, 2] = 9
        # The fourth regime is reported separately from the primary ratios.
        wall[:, 3, :, 2] *= 3
        cpu[:, 3, :, 2] *= 3
        result = s.grade({"wall": wall, "cpu": cpu, "counts": counts})
        np.testing.assert_allclose(result["ratio"], [0.6, 0.7, 1.2, 1.75])
