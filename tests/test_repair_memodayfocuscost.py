"""Synthetic checks of R9289 packed inputs and R9290 efficiency criteria."""

import unittest

import numpy as np
from rtm_repair_memodayfocuscost_measure import pack, schedule
from rtm_repair_memodayfocuscost_score import rules

eq = np.testing.assert_array_equal


class FocusCostInputs(unittest.TestCase):
    def setUp(self):
        edges = np.array([[2, 3], [0, 2], [3, 1], [1, 0]])
        self.index = np.stack([np.roll(edges, i % 4, axis=0) for i in range(64)])
        self.states = np.arange(256 * 1024, dtype=np.float32).reshape(256, 1024)
        self.x = np.empty((2, 64, 4, 1024), np.float32)
        for slot, pairs in enumerate(self.index):
            rows = self.states[4 * slot : 4 * slot + 4]
            for side in (0, 1):
                self.x[side, slot] = rows[pairs[:, side]]

    def test_pack_roundtrip_and_storage(self):
        states, ids = pack(self.x, self.index)
        eq(states, self.states)
        self.assertEqual(states.dtype, np.float32)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.shape, (2, 64, 4))
        self.assertEqual(states.nbytes, 1024**2)
        eq(np.bincount(ids.ravel()), np.full(256, 2))
        eq(states[ids], self.x)

    def test_conflicting_copies_of_one_prompt_are_rejected(self):
        self.x[0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            pack(self.x, self.index)

    def test_unbalanced_or_invalid_addresses_even_with_identical_states(self):
        self.x.fill(0)
        for address in (-1, 4, 0):
            with self.subTest(address=address):
                index = self.index.copy()
                index[0, 0, 0] = address
                with self.assertRaises(ValueError):
                    pack(self.x, index)

    def test_incomplete_state_or_index(self):
        with self.assertRaises(ValueError):
            pack(self.x[..., :-1], self.index)
        with self.assertRaises(ValueError):
            pack(self.x, self.index[:, :3])


class FocusCostSchedule(unittest.TestCase):
    def test_all_seven_readers_once_per_round_in_registered_order(self):
        order = schedule()
        eq(np.sort(order, axis=1), np.tile(np.arange(7), (24, 1)))
        rng = np.random.default_rng(928901)
        for row in order:
            eq(row, rng.permutation(7))
        eq(schedule(), order)


class FocusCostRules(unittest.TestCase):
    def setUp(self):
        self.ci = np.array([[1.01, 1.5]] * 4 + [[0.01, 0.2]])
        # Only the internal reader and its folded equivalent enter the saving.
        self.elapsed = np.array([1000, 10, 2000, 1200, 600, 250, 900], np.int64)

    def check_flags(self, superior, reduced, stable=True):
        result = rules(stable, self.ci, self.elapsed)
        self.assertEqual(bool(result["superior"]), superior)
        self.assertEqual(bool(result["reduced"]), reduced)

    def test_unstable_replay_invalidates_both_claims(self):
        self.check_flags(False, False, stable=False)

    def test_every_direct_ratio_must_strictly_exceed_one(self):
        for arm in range(4):
            for low in (0.99, 1.0, np.nextafter(1.0, np.inf)):
                with self.subTest(arm=arm, low=low):
                    self.ci[arm, 0] = low
                    self.check_flags(low > 1, True)
            self.ci[arm, 0] = 1.01

    def test_ten_percent_saving_is_inclusive_to_the_nanosecond(self):
        for elapsed in (899, 900, 901):
            with self.subTest(elapsed=elapsed):
                self.elapsed[6] = elapsed
                self.check_flags(True, elapsed <= 900)

    def test_saving_confidence_limit_must_be_strictly_positive(self):
        for low in (-0.01, 0.0, 0.001):
            with self.subTest(low=low):
                self.ci[4, 0] = low
                self.check_flags(True, low > 0)
