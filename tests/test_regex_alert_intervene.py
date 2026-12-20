import unittest

import numpy as np
import rtm_regex_alert_intervene as m


class NativeAlerts(unittest.TestCase):
    def test_route_all_actions(self):
        q, response = m.run_checks(21)
        self.assertEqual(len(set(q[:, :, 1].flat)), 42)
        np.testing.assert_array_equal(
            response, np.tile([[0, 0], [1, 0], [1, 1]], (21, 1, 1))
        )
        actions = np.arange(2 * 3 * 5 * 21).reshape(2, 3, 5, 21) % 3
        selected = m.route(actions, response)
        self.assertEqual(selected.shape, (2, 3, 5, 21, 3))
        for j, out in enumerate(([-1] * 3, [0, 1, 1], [0, 0, 1])):
            self.assertTrue((selected[actions == j] == out).all())
        with self.assertRaises(ValueError):
            m.route(actions + 1, response)

    def test_only_chosen_reply_observed(self):
        _, reply = m.run_checks(7)
        for j in (0, 1, 2):
            actions = np.full(7, j)
            other = reply.copy()
            if j:
                other[:, :, 2 - j] ^= 1
            else:
                other ^= 1
            np.testing.assert_array_equal(
                m.route(actions, reply), m.route(actions, other)
            )
