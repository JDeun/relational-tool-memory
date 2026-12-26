"""MARJORAM sampling checks with a mock trial."""

import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import rtm_repair_memodaydory_marjoram as marjoram

OBS = [1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1]


class MarjoramTests(unittest.TestCase):
    def test_forced_conditions_and_assigned_responses(self):
        with patch.object(marjoram, "trial", return_value=OBS) as trial:
            sample = marjoram.device(13, 2)
        self.assertEqual((sample["seed"], sample["repeats"]), (13, 2))
        self.assertEqual(trial.call_count, 32)
        self.assertEqual(
            Counter(tuple(row[:4]) for row in sample["rows"]),
            {key: 2 for key in product((-1, 1), repeat=4)},
        )
        for row in sample["rows"]:
            cmd = row[3]
            self.assertEqual(row[4:], [*OBS[:5], cmd, -cmd, cmd])

    def test_stream_changes_with_sample_size_and_device_but_wiring_is_fixed(self):
        def initial(seed, repeats):
            with patch.object(marjoram, "trial", return_value=OBS) as trial:
                marjoram.device(seed, repeats)
            rng, hw = trial.call_args.args[:2]
            return rng.getstate(), hw

        state, hw = initial(11, 1)
        larger, same_hw = initial(11, 2)
        self.assertEqual((state, hw), initial(11, 1))
        self.assertEqual(hw, same_hw)
        self.assertNotEqual(state, larger)
        self.assertNotEqual(state, initial(12, 1)[0])
