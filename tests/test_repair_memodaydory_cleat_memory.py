"""Handwritten CLEAT evidence, with short audits and contradictory pairs."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_cleat_memory as memory


def _pairs(primary, instrument):
    # The baseline flips in both records, but only the latter changes cause.
    same = [[0, 1, 0], [1, 0, 1]]
    switched = [[0, 1, 0], [1, 1, 0]]
    logs = {"0": same, "1": switched}
    return [[logs[a], logs[b]] for a, b in zip(primary, instrument, strict=True)]


def _toy():
    low = _pairs("000111", "100011")
    high = _pairs("000111", "011100")
    return {
        "calibration": [[low, low, high, high], [high, low, high, low]],
        "audit": [_pairs("0011", "0001"), _pairs("0111", "1100")],
        "slots": [[1, 0], [0, 0]],
    }


class CleatMemory(unittest.TestCase):
    def test_interventions(self):
        pairs = _pairs("01", "10")
        np.testing.assert_array_equal(memory.changes(pairs), [[0, 1], [1, 0]])
        self.assertEqual(memory.changes(pairs[0][0]).shape, ())
        for bad in ([1, 1, 1], [0, 1, 1], [2, 1, 0]):
            with self.assertRaises(ValueError):
                memory.changes([[0, 1, 0], bad])

    def test_pairing_and_strict_audit(self):
        history = _toy()
        self.assertTrue(memory.unpaired(history))
        outcome = memory.select(history)
        np.testing.assert_array_equal(outcome, [[0, 1], [1, -1], [1, 0]])
        for row in outcome:
            self.assertEqual(row.dtype, np.int64)
            self.assertEqual(row.shape, (2,))
        # Context 1 has one latent positive and one instrument mismatch.
        history["audit"][1] = _pairs("0111", "1000")
        np.testing.assert_array_equal(memory.select(history)[2], [1, 1])
        history["calibration"][0][0] = _pairs("100111", "100011")
        self.assertFalse(memory.unpaired(history))

    def test_reversal_keeps_conflicting_pairs(self):
        history = _toy()
        frozen = deepcopy(history)
        edited = memory.reverse(history, 0)
        np.testing.assert_array_equal(memory.select(edited), [[0, 1], [-1, -1], [1, 0]])
        for key in ("calibration", "audit"):
            self.assertEqual(edited[key][1], history[key][1])
            before = memory.changes(history[key][0])
            after = memory.changes(edited[key][0])
            np.testing.assert_array_equal(before[..., 0] ^ after[..., 0], 1)
            np.testing.assert_array_equal(before[..., 1], after[..., 1])
        self.assertEqual(memory.reverse(edited, 0), history)
        self.assertEqual(memory.reverse(memory.reverse(edited, 0), 0), edited)
        self.assertEqual(edited["slots"], history["slots"])
        edited["slots"][0][0] = 0
        self.assertEqual(history, frozen)

    def test_reroute_with_arrays(self):
        history = {k: np.array(v) for k, v in _toy().items()}
        switched = memory.reroute(history, 1)
        np.testing.assert_array_equal(
            memory.select(switched), [[0, 0], [1, -1], [1, 0]]
        )
        np.testing.assert_array_equal(switched["audit"], history["audit"])
        np.testing.assert_array_equal(
            switched["calibration"][0], history["calibration"][0]
        )
        replay = memory.reroute(switched, 1)
        for key, block in history.items():
            np.testing.assert_array_equal(replay[key], block)
            self.assertFalse(np.shares_memory(switched[key], block))

    def test_ambiguous(self):
        history = _toy()
        low, _, high, _ = history["calibration"][0]
        for rows in ([low] * 4, [low, high, high, high]):
            history["calibration"][0] = rows
            with self.assertRaises(ValueError):
                memory.select(history)
        with self.assertRaises(IndexError):
            memory.reverse(history, -1)
