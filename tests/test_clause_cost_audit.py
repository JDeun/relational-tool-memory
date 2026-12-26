"""Only mock outcomes are used, with explicit dependence on record index."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_clause_cost_audit as audit


class ClauseCostTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5983)
        bits = rng.integers(2, size=(4, 4, 4))
        bits[:, 0] = 0
        outcomes = rng.integers(4, size=(4, 4, 4, 31))
        outcomes[:, :, 3, :] = 3
        self.table = self.enterContext(
            patch.object(audit.verify, "counterfactuals", return_value=(bits, outcomes))
        )
        choice = rng.integers(4, size=(2, 9, 4, 96, 4, 3))
        family = np.arange(4)[:, None]
        state = np.arange(4)
        flag = bits[family, choice[..., 0, None], state]
        selected = np.take_along_axis(choice, flag + 1, axis=-1)
        index = np.repeat(np.arange(24), 4)[:, None, None]
        status = outcomes[family, state, selected, index]
        cost = np.array([0.0, 1.0, 2.0, 0.65])[status] + 0.06 * (
            choice[..., 0, None] != 0
        )
        part = np.zeros((2, 9, 3, 24))
        for i, h in enumerate((0, 2, 4, 6)):
            q = (h + 0.5) / 7
            for world, rate in enumerate((q, 1 - q, 0.5)):
                for offset in range(4):
                    expected = rate if offset in (0, 3) else 1 - rate
                    masses = np.array(
                        [0.17, 0.7 * (1 - expected), 0.7 * expected, 0.13]
                    )
                    loss = cost[:, :, i, offset::4] @ masses
                    part[:, :, world] += loss.mean(-1) / 16
        self.args = choice, flag, selected, status, part

    def test_branch_and_record_alignment(self):
        self.assertLess(audit.check(*self.args), 1e-14)
        self.table.assert_called_once_with()
        self.table.return_value[1][:, :, :, 23] = (
            self.table.return_value[1][:, :, :, 23] + 1
        ) % 4
        with self.assertRaisesRegex(ValueError, "status"):
            audit.check(*self.args)

    def test_reject_inconsistent_logs(self):
        for field in (1, 2, 3):
            args = list(self.args)
            args[field] = args[field].copy()
            args[field][-1, -1, -1, -1, -1, -1] ^= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check(*args)

    def test_world_weights_and_billing(self):
        *events, cost = self.args
        for wrong in (
            cost[:, :, [1, 0, 2]],
            cost + 0.06,
            cost[:, :, :, :-1],
            cost * np.nan,
        ):
            with self.assertRaises(ValueError):
                audit.check(*events, wrong)
        self.assertLessEqual(audit.check(*events, cost + 1e-13), 1e-12)

    def test_bad_codes_and_shape(self):
        choice, *events = self.args
        for bad in (choice[..., 0], choice.astype(float), choice - 1, choice + 4):
            with self.assertRaises(ValueError):
                audit.check(bad, *events)
        self.table.assert_not_called()
