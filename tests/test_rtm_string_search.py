import itertools
import unittest

from rtm_string_protocol import Episode
from rtm_string_search import atoms, edits, enumerate_rules, nearby


def reference(a, b):
    d = list(range(len(a) + 1))
    for c in b:
        row = [d[0] + 1]
        for i, x in enumerate(a):
            row.append(min(d[i + 1] + 1, row[-1] + 1, d[i] + int(c != x)))
        d = row
    return d[-1]


class Induction(unittest.TestCase):
    def test_cost(self):
        pool = ["".join(p) for j in range(5) for p in itertools.product("ac", repeat=j)]
        for a, b in itertools.product(pool, repeat=2):
            self.assertEqual(edits(a, b), reference(a, b))

    def test_infer(self):
        rows = [
            (s,)
            for s in (
                "Pine Red",
                "Sun Indigo",
                "Moon Lime",
                "Cloud Blue",
                "Frost Teal",
                "Bird Plum",
            )
        ]
        rules = atoms(rows)
        options, _, _ = enumerate_rules(rows, ("Red-P", "Indigo-S"), rules)
        self.assertIn(("Teal-F", "Plum-B"), [v[-2:] for v in options])
        self.assertEqual(len(options), len(set(options)))
        updated, _, _ = enumerate_rules(
            rows, ("Red-P", "Indigo-S"), rules, (2, "Lime-M")
        )
        self.assertTrue(all(v[2] == "Lime-M" for v in updated))

    def test_copy(self):
        self.assertEqual(
            nearby([("aa",), ("zz",), ("ab",), ("zzx",)], ["1", "2"]), ("1", "2")
        )

    def test_budget(self):
        dataset = {
            "support": [[["x"], "a"], [["y"], "b"]],
            "test": [[[str(x)], str(x + 1)] for x in range(6)],
        }
        e = Episode(0, dataset)
        self.assertFalse(set(e.rows[-2:]) & set(e.rows[:-2]))
        with self.assertRaises(ValueError):
            e.tool()(e.probes)
        f = e.tool()
        f(0)
        with self.assertRaises(ValueError):
            f(1)
        self.assertEqual(sum(a != b for a, b in zip(e.clean, e.dirty, strict=True)), 1)
