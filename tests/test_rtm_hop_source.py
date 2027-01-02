import json
import unittest

import rtm_hop_source as s


def pair():
    q = {
        "Where is the stadium?": "Pine Grove",
        "What team is from Pine Grove?": "Storm Runners",
        "Who coaches Storm Runners?": "Ada",
    }
    r = {
        "question": "Find the coach for this stadium.",
        "answer": "Ada",
        "sub_task": q,
        "tools": {
            k: {"name": str(i), "description": "venue sport leadership"}
            for i, k in enumerate(q)
        },
    }
    m = {
        "question": r["question"],
        "answer": r["answer"],
        "question_decomposition": [{"question": k, "answer": v} for k, v in q.items()],
    }
    m["question_decomposition"][-1]["details"] = []
    return r, m


class Sources(unittest.TestCase):
    def test_paths(self):
        r, m = pair()
        self.assertTrue(s.eligible(r, m))
        self.assertEqual(s.path(r), [(0, 1), (1, 2)])
        r["sub_task"] = dict(reversed(r["sub_task"].items()))
        self.assertEqual(s.path(r), [(2, 1), (1, 0)])
        self.assertTrue(s.eligible(r, m))
        m["question_decomposition"][-1]["answer"] = "different"
        self.assertFalse(s.aligned(r, m))

    def test_no_multiply_exposed(self):
        r, _ = pair()
        r["question"] += " Pine Grove."
        self.assertEqual(s.edges(r, True), [(1, 2)])
        r, _ = pair()
        next(iter(r["tools"].values()))["description"] = "Pine Grove"
        self.assertEqual(s.edges(r, True), [(1, 2)])
        r, _m = pair()
        r["sub_task"]["Which state contains Pine Grove?"] = "Mystery"
        r["tools"]["Which state contains Pine Grove?"] = {}
        self.assertEqual(s.edges(r, True), [(1, 2)])

    def test_duplicates(self):
        r, m = pair()
        self.assertFalse(list(s.pairs([r], [m, m])))
        with self.assertRaises(ValueError):
            list(s.pairs([r, r], [m]))
        with self.assertRaises(ValueError):
            json.loads('{"a":3,"a":5}', object_pairs_hook=s.unique)
        self.assertFalse(s.has("team", "teams"))
