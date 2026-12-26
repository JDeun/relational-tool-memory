"""R7365. Synthetic checks of common faults, skipped slots and matched votes."""

import unittest

import numpy as np
from rtm_repair_rulebatch_counts import groups, reduce


class RuleBatchCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7365)
        self.env = [
            (p, e) for p in (0.25, 0.50, 0.70, 0.95) for e in (0.05, 0.20, 0.35)
        ]
        self.bins = rng.permutation([(i, j) for i in range(16) for j in range(16 - i)])
        self.old = {
            "category": np.full((16, 4, 2), 3, np.int8),
            "bins": self.bins,
            "state": np.broadcast_to(
                np.arange(4)[None, :, None, None, None], (16, 4, 2, 136, 5)
            ).copy(),
        }
        self.state = np.broadcast_to(
            np.arange(4)[None, None, :, None, None], (4, 16, 4, 2, 136)
        ).copy()
        self.index = rng.permutation(np.array(list(np.ndindex(8, 2, 2, 4)))[:, :3])

    def test_reference_count_and_unchanged_histories(self):
        for k in range(3):
            self.state[1 + k, 1] = k
        mix = reduce(self.old, self.state)
        self.assertEqual(mix.shape, (2, 12, 16, 4, 7))
        np.testing.assert_allclose(mix.sum(3), 1)
        for i, (p, e) in enumerate(self.env):
            prior = np.array([p] + [(1 - p) / 3] * 3)
            np.testing.assert_allclose(
                mix[:, i, :, :, :6], np.broadcast_to(prior[:, None], (2, 16, 4, 6))
            )
            np.testing.assert_allclose(
                mix[0, i, 1, :, 6], [(1 - e) ** 2, 2 * e * (1 - e), e**2, 0]
            )
            np.testing.assert_allclose(mix[1, i, 1, :, 6], [1 - e, 0, e, 0])
            for s in (0, 11):
                np.testing.assert_allclose(mix[:, i, s, :, 6], np.tile(prior, (2, 1)))

    def test_skipped_peers_and_shared_local_bit(self):
        # Only slots 0 and 11 can have a double disagreement. State 1
        # requires both an unswapped local observation and a swapped peer.
        self.old["category"][[0, 11], :, 1] = 1
        decision = np.zeros((16, 4, 2, 136), np.int8)
        decision[:, :, 0] = self.bins[:, 0] > 0
        self.old["state"][..., 2] = decision
        self.state[:] = decision
        self.state[1:, [0, 11]] = np.arange(4)[None, None, :, None, None]
        mix = reduce(self.old, self.state)
        np.testing.assert_allclose(mix[..., 2], mix[..., 5])
        np.testing.assert_allclose(mix[1, :, :, 1, 5], 0)
        for i, (_, e) in enumerate(self.env):
            for s in range(16):
                n = 1 if s in (0, 11) else 2
                self.assertAlmostEqual(mix[0, i, s, 1, 5], (1 - e) * (1 - (1 - e) ** n))
                if n == 2:
                    np.testing.assert_allclose(mix[:, i, s, 1, 6], 0)

    def test_reference_local_and_peer_dependence(self):
        # Slot 2 splits only when its historical state is damaged. A
        # decision requires that split, two reference faults and a local fault.
        self.old["category"][2, 1:] = 2
        self.state[1:] = 0
        self.state[3, :, :, 1] = self.bins[:, 1] > 0
        self.state[1:, [0, 11]] = np.arange(4)[None, None, :, None, None]
        mix = reduce(self.old, self.state)
        np.testing.assert_allclose(mix[:, :, 2, 1, 6], 0)
        for i, (p, e) in enumerate(self.env):
            self.assertAlmostEqual(mix[0, i, 3, 1, 6], (1 - p) * e**3)
            self.assertAlmostEqual(mix[1, i, 3, 1, 6], (1 - p) * e)

    def test_ticket_order_and_method_selection(self):
        mode, env, slot, policy = np.indices((2, 12, 16, 7))
        final = (mode + env + slot + policy) % 4
        mix = np.eye(4)[final].swapaxes(-1, -2)
        raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        good = np.where(self.index[:, 2] == 0, 1, -1)
        raw[:, :, 1] = 1
        raw[..., 5] = -1
        raw[:, :, 0, :, 4] = good
        raw[:, :, 0, :, 6] = -good
        target = (self.index[:, :2] @ [2, 1]) % 4
        hits = np.arange(4)[:, None] == target
        raw[0, :, 0, :, 250] = np.where(hits, good, -good)
        raw[1, :, 0, :, 250] = -raw[0, :, 0, :, 250]
        result = groups(self.index, raw, mix)
        self.assertEqual(result.shape, (2, 2, 12, 8, 7, 250))
        np.testing.assert_allclose(result[..., :4], 0.5)
        np.testing.assert_allclose(result[..., 4], 1)
        np.testing.assert_allclose(result[..., 5], 0)
        np.testing.assert_allclose(result[..., 6:-1], 0.5)
        aligned = (mode + env + policy) % 4 == 0
        np.testing.assert_allclose(result[0, ..., -1], aligned[:, :, ::2])
        np.testing.assert_allclose(result[1, ..., -1], ~aligned[:, :, ::2])

    def test_invalid_inputs(self):
        self.state.flat[0] = 5
        with self.assertRaises(ValueError):
            reduce(self.old, self.state)
        self.state.flat[0] = 0
        self.bins[1] = self.bins[0]
        with self.assertRaises(ValueError):
            reduce(self.old, self.state)
        with self.assertRaises(ValueError):
            groups(
                self.index, np.zeros((2, 4, 2, 128, 251)), np.zeros((2, 12, 16, 4, 7))
            )
