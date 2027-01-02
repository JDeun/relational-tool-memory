import random
import unittest

from rtm_hop_links import expose, split
from test_rtm_hop_source import pair


class SplitChecks(unittest.TestCase):
    def test_order(self):
        r, _ = pair()
        for t in r["tools"].values():
            t["parameters"] = {
                "required": ["name"],
                "properties": {"name": {"type": "string"}},
            }

        def view():
            return expose(r, "family", random.Random(1))

        a = view()
        r["sub_task"] = dict(reversed(r["sub_task"].items()))
        r["tools"] = dict(reversed(r["tools"].items()))
        r["answer"] = "changed"
        self.assertEqual(view(), a)
        self.assertEqual([x["options"][i]["name"] for x, i, _ in a], ["1", "2"])
        for x, i, f in a:
            self.assertEqual(set(x), {"question", "observed", "options", "producer"})

    def test_disjoint(self):
        keys = [
            {"p:" + str(i // 2), "g:" + str(i // 4), "shared:" + str(i // 3)}
            for i in range(40)
        ]
        buckets = split(keys, 10)
        seen = set()
        for bucket in buckets:
            s = set.union(*(keys[i] for i in bucket))
            self.assertFalse(s & seen)
            seen.update(s)
        self.assertEqual(buckets, split(keys, 10))
