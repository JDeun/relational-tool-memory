import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_partial as partial

base = partial.base


def combined(index, ch):
    return base.apply(base.ORDERS[index], "|".join(base.parts(ch)))


class PartialDesign(unittest.TestCase):
    def test_small_mock_draw_order_and_coupling(self):
        shape = (4, 4)
        zeros = np.zeros(shape, dtype=np.int64)
        ones = np.ones_like(zeros)
        rng = Mock()
        rng.integers.side_effect = [
            zeros,
            np.tile(np.arange(4), (4, 1)),
            ones,
            zeros,
            2 * ones,
            zeros,
            ones,
        ]
        rng.random.return_value = np.tile([0.0, 0.4, 0.65, 0.9], (4, 1))
        rows = partial._draw(rng, np.asarray(partial.LAMBDAS), 4)
        self.assertEqual(rows.shape, (4, 4, 8))
        self.assertEqual(
            rng.mock_calls,
            [
                *(call.integers(k, size=shape) for k in (24, 4, 2, 2, 3, 2)),
                call.random(size=shape),
                call.integers(2, size=shape),
            ],
        )
        self.assertEqual(
            ["".join(base.ORDERS[j]) for j in rows[0, :, 1]],
            ["UNHF", "NHUF", "NUFH", "FHUN"],
        )
        z = base.ORDERS.index(tuple("HFNU"))
        for row in rows.reshape(-1, 8):
            self.assertEqual(tuple(row[[0, 2, 3, 4, 5, 6]]), (0, z, 1, 0, 2, 0))
        np.testing.assert_array_equal(
            rows[:, :, 7],
            [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]],
        )


class PartialProvider(unittest.TestCase):
    def setUp(self):
        small = np.empty((2, 64, 8), dtype=np.int64)
        small[0] = (3, 15, 22, 1, 0, 2, 1, 0)
        small[1] = (3, 15, 22, 1, 0, 2, 0, 1)
        self.enterContext(patch.object(partial, "worlds", return_value=small))
        self.observed = partial.Provider()
        self.outcome = partial.Provider(outcomes=True)

    def test_flat_rows_and_real_operations(self):
        old = tuple(combined(j, "3") for j in (3, 15, 3, 3, 15, 22))
        for block, (sentinels, targets) in enumerate(
            (((22, 3), (22, 15)), ((15, 22), (3, 22)))
        ):
            for offset in (0, 31, 32, 63):
                i = block * 64 + offset
                self.assertEqual(self.observed.history(i), old)
                for peer, order in enumerate(sentinels):
                    for pair, text in enumerate(combined(order, "6").split("|")):
                        self.assertEqual(self.observed.probe(i, peer, pair), text)
                allowed = self.observed if offset < 32 else self.outcome
                self.assertEqual(
                    allowed.targets(i), tuple(combined(j, "9") for j in targets)
                )

    def test_phase_barrier_at_each_boundary(self):
        with patch.object(base, "apply", side_effect=AssertionError):
            for i in (0, 31, 32, 63, 64, 95, 96, 127):
                blocked = self.outcome if i % 64 < 32 else self.observed
                with self.assertRaises(PermissionError):
                    blocked.targets(i)
                with self.assertRaises(PermissionError):
                    self.outcome.history(i)
                with self.assertRaises(PermissionError):
                    self.outcome.probe(i, 1, 0)

    def test_duplicate_and_invalid_requests(self):
        calls = (
            (self.observed.history, (95,)),
            (self.observed.probe, (96, 0, 2)),
            (self.observed.targets, (95,)),
            (self.outcome.targets, (96,)),
        )
        for function, args in calls:
            function(*args)
        with patch.object(base, "apply", side_effect=AssertionError):
            for function, args in calls:
                with self.assertRaises(ValueError):
                    function(*args)
            for args in ((128, 0, 0), (-1, 0, 0), (32, 2, 0), (33, 0, 6), (True, 1, 0)):
                with self.assertRaises(ValueError):
                    self.observed.probe(*args)
            with self.assertRaises(TypeError):
                partial.Provider(outcomes=1)
