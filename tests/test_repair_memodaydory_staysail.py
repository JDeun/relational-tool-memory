"""Small, deterministic examples for layout, source and write scope."""

import json
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_staysail as s


class Dummy:
    def layer(self, x, index):
        if index != 0:
            raise ValueError(index)
        return x + x.cumsum(1) / 4


@unittest.skipIf(torch is None, "torch")
class Staysail(unittest.TestCase):
    def test_layout(self):
        for gap in (1, 2, 3, 4):
            for rev in (0, 1):
                for decoy in (0, 1, 2):
                    markers, edit = s.layout(
                        gap, rev, decoy, [1, 0, 1, 0, 16 - 3 * (gap + 1)]
                    )
                    self.assertEqual(int(markers[0] > markers[1]), rev)
                    self.assertEqual(sorted(markers).index(markers[2]), decoy)
                    values = [m + gap for m in markers]
                    self.assertEqual(len(set(markers + values + [edit])), 7)
                    self.assertLess(max(values), edit)
                    self.assertLess(edit, 19)
        with self.assertRaises(ValueError):
            s.layout(1, 0, 0, [0] * 5)

    def test_only_one(self):
        items = (("a", "b"), ("c", "d"))
        self.assertEqual(s.replacement(items, 0, 1), (("a", "a"), ("c", "d")))
        self.assertEqual(s.replacement(items, 1, 0), (("a", "b"), ("d", "d")))
        self.assertEqual(items, (("a", "b"), ("c", "d")))

    def test_roles(self):
        x = torch.arange(32, dtype=torch.float64).reshape(2, 2, 8)
        y = s.select(x, torch.tensor([[0, 1], [0, 0]]))
        self.assertTrue(torch.equal(x[0], y[0]))
        self.assertTrue(torch.equal(x[1, 0], y[1, 1]))
        self.assertTrue(torch.equal(y[1, 0], y[1, 1]))

    def test_prefix(self):
        x = torch.ones((1, 20, 8), dtype=torch.float64)
        role = x.new_tensor([[1.0, 2.0]])[:, :, None].expand(1, 2, 8)
        slots, hidden, left, right = s.write(Dummy(), x, role, x[:, :2])
        self.assertTrue(s.b.identical(slots[:, :, -1], role))
        self.assertTrue(s.b.identical(hidden[:, 0, :19], hidden[:, 1, :19]))
        self.assertFalse(s.b.identical(hidden[:, 0, -1], hidden[:, 1, -1]))
        self.assertTrue(s.b.identical(left, s.o.design(role, x[:, :2])))
        self.assertFalse(s.b.identical(left, right))

    def test_aggregation(self):
        record = {"hits": 1, "nested": {"positive": False}}
        totals = {}
        for _ in range(3):
            s.add_counts(totals, record)
        self.assertEqual(totals, {"hits": 3, "nested": {"positive": 0}})
        with self.assertRaises(TypeError):
            s.add_counts(totals, {"rate": 0.5})
        d = {"seeds": {"1": record, "2": record}, "counts": totals}
        self.assertEqual(d, json.loads(s.display(d)))
