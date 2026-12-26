"""Small deterministic checks for MINT, with hand-specified sign draws."""

import unittest
from itertools import product
from random import Random
from unittest.mock import Mock, patch

import rtm_repair_memodaydory_mint as mint

IDENTITY = mint.Wiring(True, 0, (0, 1, 2), (0, 1, 2), (1,) * 7, 27, 13)


class MintTests(unittest.TestCase):
    def test_device_parameters_cycle_for_future_seeds(self):
        expected = (
            (True, 0, 27, 13),
            (False, 1, 21, 11),
            (True, 2, 24, 12),
            (False, 0, 29, 14),
        )
        for seed, settings in zip(mint.SEEDS, expected, strict=True):
            for value in (seed, seed + 4):
                hw = mint.wiring(value)
                self.assertEqual(hw, mint.wiring(value))
                self.assertEqual((hw.forward, hw.target, hw.marker, hw.share), settings)
                self.assertEqual(sorted(hw.a_order), [0, 1, 2])
                self.assertEqual(sorted(hw.z_order), [0, 1, 2])
                self.assertEqual(len(hw.polarity), 7)
                self.assertTrue(set(hw.polarity) <= {-1, 1})

    def test_permutations_and_display_polarity_follow_raw_sharing(self):
        rng = Mock(spec=Random)
        rng.randrange.return_value = 0
        hw = IDENTITY._replace(
            target=1,
            a_order=(2, 0, 1),
            z_order=(1, 2, 0),
            polarity=(1, -1, -1, -1, -1, 1, 1),
        )
        self.assertEqual(
            mint.trial(rng, hw, 1, -1, 1),
            [-1, -1, 1, 1, 1, -1, -1, -1, -1, -1, 1],
        )

    def test_gate_and_accuracy_boundaries(self):
        rng = Mock(spec=Random)
        rng.randrange.side_effect = [22, 24, 22, 22, 27, 13, 30, 28, 25, 24]
        self.assertEqual(
            mint.trial(rng, IDENTITY, 1, 1, 1),
            [-1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1],
        )
        self.assertEqual(
            [args[0] for args, _ in rng.randrange.call_args_list],
            [32] * 5 + [16] + [32] * 4,
        )

    def test_only_connected_forward_path_reacts_to_command(self):
        # U and the final D sign are both wrong. The fresh reading is correct.
        for forward, link, expected in (
            (True, 1, [1, -1]),
            (False, 1, [1, 1]),
            (True, -1, [-1, -1]),
        ):
            rng = Mock(spec=Random)
            rng.randrange.side_effect = [0, 0, 0, 23, 0, 12, 29, 29, 0, 0]
            hw = IDENTITY._replace(forward=forward)
            self.assertEqual(mint.trial(rng, hw, 1, 1, link)[5:7], expected)

    def test_fresh_trial_per_condition_and_only_assigned_replies(self):
        obs = [1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1]
        with patch.object(mint, "trial", return_value=obs) as sample:
            result = mint.device(mint.SEEDS[0], repeats=1)
        self.assertEqual(sample.call_count, 16)
        self.assertEqual(set(result), {"seed", "rows"})
        self.assertEqual(
            {tuple(row[:4]) for row in result["rows"]},
            set(product((-1, 1), repeat=4)),
        )
        for row in result["rows"]:
            command = row[3]
            self.assertEqual(row[4:], [*obs[:5], command, -command, command])
