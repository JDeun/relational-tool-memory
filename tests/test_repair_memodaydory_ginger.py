"""Hand-built frozen choices for GINGER, without truth labels."""

import unittest
from unittest.mock import Mock

import rtm_repair_memodaydory_ginger as ginger


def table(action):
    rows = [None] * 32
    rows[21] = [action, 3, 2, 0, 1, 3, 2, 1, 0, 1, 2, 2, 3, 0, 3]
    return rows


class GingerTest(unittest.TestCase):
    def test_only_requested_replies_once(self):
        reveal = Mock(side_effect={2: -1, 6: 1}.__getitem__)
        policies = {
            "mid": table(2),
            "same": table(2),
            "other": table(6),
            "stop": table(0),
        }
        result = ginger.predict(policies, [1, -1, 1, -1, 1], reveal)
        self.assertEqual([c.args for c in reveal.call_args_list], [(2,), (6,)])
        self.assertEqual(
            result,
            {"mid": [2, 3], "same": [2, 3], "other": [6, 3], "stop": [0, 2]},
        )

    def test_stop_needs_no_replies_or_labels(self):
        block = {"device": 7, "q": "3/8", "histories": [[1, -1, 1, -1, 1]]}
        policy = {"device": 7, "q": "3/8", "policies": {"mid": table(0)}}
        result = ginger.apply([policy], [block])
        self.assertEqual(
            result, [{"device": 7, "q": "3/8", "predictions": {"mid": [[0, 2]]}}]
        )

    def test_distinct_events_with_the_same_history(self):
        block = {
            "device": 7,
            "q": "3/8",
            "histories": [[1, -1, 1, -1, 1]] * 2,
            "replies": [[1], [-1]],
        }
        policy = {"device": 7, "q": "3/8", "policies": {"mid": table(1)}}
        result = ginger.apply([policy], [block])
        self.assertEqual(result[0]["predictions"]["mid"], [[1, 1], [1, 0]])
