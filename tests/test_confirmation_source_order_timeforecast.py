import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_timeforecast as m


class TestTimeForecast(unittest.TestCase):
    def test_fourth_state(self):
        table = np.broadcast_to(np.arange(64), (2, 3, 13, 64))
        rows = 2 * m.data.CATALOG[:, 0] + m.data.CATALOG[:, 1]
        i, means = m.lookup(rows, table)
        np.testing.assert_array_equal(i, np.arange(64))
        np.testing.assert_array_equal(means[..., 0, 0, 0], np.arange(64))
        with self.assertRaises(ValueError):
            m.lookup(np.column_stack((rows, rows[:, 0])), table)

    def test_disjoint_digits(self):
        self.assertFalse(set(m.CH) & set(m.data.CH))
        for ch in m.CH:
            values = np.array(
                [
                    m.data.base.apply(order, "|".join(m.data.base.parts(ch)))
                    for order in m.data.base.ORDERS
                ]
            )
            np.testing.assert_array_equal(m.paired.decode(values, ch), np.arange(24))

    def test_wrong_order(self):
        catalog = m.data.CATALOG
        moved = catalog.copy()
        moved[:, 1] = catalog[:, 1, [1, 0, 2]]
        np.testing.assert_array_equal(moved, catalog[m.live.DONOR])
        np.testing.assert_array_equal(catalog, moved[m.live.DONOR])
