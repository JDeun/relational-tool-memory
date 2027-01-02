"""Artificial paired histories for R9495 time-to-decision gates."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodaytailcost_score import compare, targets
from rtm_repair_memodaytailcost_verify import check


class TailCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.index = edges(2)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.tick = rng.integers(9, size=32, dtype=np.uint8)
        self.order = np.stack([rng.permutation(5) for _ in range(32)])
        self.lengths = np.tile([300, 320], (16, 1))
        self.ref = rng.normal(size=(10, 9, 16, 16))
        self.ref[:] = self.ref[:1]
        self.plan = {"tick": self.tick, "order": self.order}
        sample = self.ref[0, self.tick, np.arange(32) % 16]
        ns = np.full((32, 5, 3), 11_000_000, dtype=np.int64)
        ns[:, 0, 0] = 10_000_000
        ns[:, :, 2] = np.arange(32)[:, None] + 1
        self.raw = {
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 5)).copy(),
            "ns": ns,
            "scores": np.repeat(sample[:, None], 5, axis=1).astype(np.float32),
            "tick": self.tick.copy(),
            "order": self.order.copy(),
            "lengths": np.tile(self.lengths, (2, 1)),
        }

    def evaluate(self):
        saved = compare(
            self.raw, self.plan, self.lengths, self.ref, targets(self.index, self.truth)
        )
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.ref,
            self.lengths,
            self.tick,
            self.order,
        )
        return saved

    def test_inclusive_rate_and_paired_total_peak(self):
        result = self.evaluate()
        self.assertTrue(result["efficient"])
        np.testing.assert_array_equal(result["totalBytes"], [101] * 5)
        self.raw["ns"][1, 3, 0] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [True, True, False, True])
        self.assertFalse(result["efficient"])

    def test_cost_and_sign_changes_disable_gate(self):
        self.raw["ns"][-1, 0, 2] += 1
        self.assertFalse(self.evaluate()["efficient"])
        self.raw["ns"][-1, 0, 2] -= 1
        self.ref[3, self.tick[0], 0, 0] = 1e-6
        self.raw["scores"][0, 2, 0] = -1e-6
        result = self.evaluate()
        self.assertLess(result["scoreError"][2], 1e-4)
        self.assertEqual(result["flips"][2], 1)
        self.assertFalse(result["valid"])
        self.assertFalse(result["wins"].any())

    def test_setup_mismatch_and_excess_error(self):
        for key in ("tick", "order", "lengths", "scores"):
            with self.subTest(key=key):
                orig = self.raw[key].copy()
                self.raw[key].flat[0] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[key] = orig
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_actual_hits_prevent_faster_inaccurate_reader_winning(self):
        self.tick[16:] = 8
        self.tick[:16] = 0
        self.raw["tick"] = self.tick.copy()
        truth = targets(self.index, self.truth)
        for site in range(32):
            for j, arm in enumerate((0, 2, 3, 6, 7)):
                score = np.where(truth[site], 1.0, -1.0)
                if j == 0 and site == 0:
                    score[0] *= -1
                self.ref[arm, self.tick[site], site % 16] = score
                self.raw["scores"][site, j] = score
        self.raw["ns"][:, 0, 0] //= 2
        result = self.evaluate()
        self.assertTrue(result["valid"])
        np.testing.assert_array_equal(result["hits"], [511, 512, 512, 512, 512])
        self.assertFalse(result["efficient"])
