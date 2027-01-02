import unittest
from copy import deepcopy

from rtm_event_replay497 import decision, features, observation, replay, scene


def sample():
    x = {
        "name": "lamp (ID: 4)",
        "type": "Lamp",
        "contains": [],
        "properties": {"on": False},
        "uuid": 4,
    }
    return {"objects": [x], "lastAction": "turn on lamp (ID: 4)"}


class GroupedReplay(unittest.TestCase):
    def test_time_assignment(self):
        start = sample()
        finish = deepcopy(start)
        finish["objects"][0]["properties"]["on"] = True
        self.assertFalse(any("4" in t for t in features(start, start["lastAction"])))
        for mask in range(4):
            mid = finish if mask & 1 else start
            end = (start if mask & 1 else finish) if mask & 2 else mid
            row = {
                "game": "test",
                "current_state": start,
                "action_state": mid,
                "tick_state": end,
            }
            self.assertEqual(observation(row)[-1], mask)

    def test_order(self):
        a = sample()
        a["objects"][0]["contains"] = ["q", "a"]
        b = deepcopy(a)
        b["objects"][0]["contains"].reverse()
        b["observation"] = "later"
        self.assertEqual(scene(a), scene(b))

    def test_hide_group(self):
        a = ("verb:move", "token")
        b = ("verb:open", "token")
        rows = {
            "aaa": [("move", 1, a, 3), ("open", 2, b, 2)],
            "bbb": [("open", 3, b, 3), ("move", 4, a, 1)],
        }
        original = list(replay(rows))
        self.assertEqual(original[0]["methods"]["delta"]["class"], [0, 0])
        self.assertEqual(original[1]["seen"], 2)
        self.assertNotEqual(original[1]["clean"], original[1]["damaged"])
        rows["bbb"][1] = ("move", 4, a, 0)
        self.assertEqual(original, list(replay(rows)))
        rows["aaa"][0] = ("move", 1, a, 1)
        r = list(replay(rows))
        self.assertEqual(r[0], original[0])
        self.assertNotEqual(r[1], original[1])
        self.assertEqual(r[1]["methods"]["dual"], r[1]["methods"]["delta"])

    def test_regret_sign(self):
        self.assertEqual(decision([0, 0, 1, 0]), (2, -1))
        self.assertEqual(decision([0, 1, 0, 0]), (1, 1))
        self.assertEqual(decision([0, 0, 0, 1]), (3, 0))
