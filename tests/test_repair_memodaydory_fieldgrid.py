"""Hand cases and a small independent rational check of the scalar reads."""

import json
import unittest
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_fieldgrid import _case, _example, _summarize


class FieldGrid(unittest.TestCase):
    def test_opposite_disagreements(self):
        example = _example((1, 1))
        expected = {
            "original": 34,
            "field": -20,
            "whole": 28,
            "delta": -54,
            "gap": -48,
            "bound": 48,
        }
        for name, value in expected.items():
            self.assertEqual(example[name], value)
        converse = _example((1, -2))
        self.assertEqual(converse["original"], -20)
        self.assertEqual(converse["field"], -20)
        self.assertEqual(converse["whole"], 28)
        self.assertEqual(converse["delta"], 0)

    def test_sign_convention_and_equal_values(self):
        cases = (
            (9, 1, 2, (1, -2), (1, 1)),  # positive to negative, field only
            (9, 1, 2, (1, -2), (1, -2)),  # negative to positive, whole only
            (5, 5, 2, (1, 1), (-1, -1)),  # zero to positive, both
            (5, 5, 0, (1, 1), (-1, 1)),  # positive to zero, both
            (5, 5, 1, (-1, 1), (-1, 1)),  # zero stays zero
        )
        summary = _summarize(cases)
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        counts = summary["all"]
        self.assertEqual(counts["boundEqual"], 5)
        self.assertEqual(counts["disagreements"], 2)
        self.assertEqual(counts["fieldOnly"], 1)
        self.assertEqual(counts["wholeOnly"], 1)
        self.assertEqual(counts["both"], 2)
        self.assertEqual(counts["zero"], {"original": 2, "field": 2, "whole": 2})
        self.assertEqual(counts["signChanges"], {"field": 3, "whole": 3})
        self.assertEqual(counts["toPositive"], {"field": 1, "whole": 2})
        self.assertEqual(counts["toNonpositive"], {"field": 2, "whole": 1})
        same = summary["sameValues"]
        self.assertEqual(same["cases"], 2)
        self.assertEqual(same["outputChanges"], {"field": 0, "whole": 1})

    def test_fraction_checks_on_partial_grid(self):
        values = ((-2, 1), (1, 2))
        for a, b, t, u, v in product((2, 7), (3, 7), range(3), values, values):
            p, q = (Q(a, 20), Q(10 - a, 20)), (Q(b, 20), Q(10 - b, 20))
            alpha = Q(t, 2)
            old, field, whole = Q(0), Q(0), Q(0)
            g = []
            for x, y, left, right in zip(p, q, u, v, strict=True):
                old += x * left + y * right
                field += (x + y) * (alpha * left + (1 - alpha) * right)
                whole += alpha * x * left / sum(p) + (1 - alpha) * y * right / sum(q)
                g.append(alpha * sum(q) * left - (1 - alpha) * sum(p) * right)
            tv = (
                sum(abs(x / sum(p) - y / sum(q)) for x, y in zip(p, q, strict=True)) / 2
            )
            row = _case(a, b, t, u, v)
            for key, expected in (
                ("original", old),
                ("field", field),
                ("whole", whole),
                ("delta", field - old),
                ("gap", field - whole),
                ("bound", tv * (max(g) - min(g))),
            ):
                self.assertIs(type(row[key]), int)
                self.assertEqual(Q(row[key], 40), expected)


if __name__ == "__main__":
    unittest.main()
