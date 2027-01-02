import unittest

import numpy as np
from rtm_repair_orientuse_policy import update as first_update
from rtm_repair_reprobe_policy import (
    edit,
    histories,
    matched_responses,
    plan,
    risk,
    update,
    weights,
)


class TwoCalls(unittest.TestCase):
    def test_conditional(self):
        for v in (0, 1):
            for r in (-1, 1):
                for q in (0.0, 0.1, 0.5, 0.9, 1.0):
                    one = weights(q, v, r)
                    np.testing.assert_array_equal(
                        edit(one), first_update(q, v, r)[0][0]
                    )
                    for c in (0.0, 0.5, 1.0):
                        both = sum(weights(q, v, r, 0, s, c) for s in (1, -1))
                        np.testing.assert_allclose(both, one)
                    for j in range(2):
                        self.assertLessEqual(risk(q, v, r, j, 0), 1.0 + 1e-12)
                    actions = plan(q, v, r)
                    self.assertEqual(actions.shape, (9,))
                    for s in (1, -1):
                        result = update(5, q, v, r, 1, s)
                        self.assertEqual(result[v], r)
                        self.assertEqual(result[1 - v], s)

    def test_one_does_not_depend_on_two(self):
        a = np.array([[f"x{i}", f"y{i}"] for i in range(64)])
        reply = a[:, 1].reshape(16, 2, 2).transpose(0, 2, 1).copy()
        data = {"historyExample": a}
        past = {
            "historyReply": reply,
            "q": np.ones((4, 16)) * 0.9999,
            "state": np.broadcast_to(
                np.arange(4)[:, None, None, None, None], (4, 2, 2, 11, 16)
            ),
        }
        second, state = histories(data, past)
        self.assertTrue((second[:, :, :, 0:2] == -1).all())
        np.testing.assert_array_equal(state[:, :, :, 0, :2], state[:, :, :, 1, :2])
        reply[2, 1] = reply[2, 1, ::-1]
        with self.assertRaisesRegex(ValueError, "responses"):
            matched_responses(data, past)
