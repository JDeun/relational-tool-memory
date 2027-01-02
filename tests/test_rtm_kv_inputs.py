import unittest

import numpy as np
from rtm_kv_inputs import digit_tokens, inputs, layout, prepare, visible
from rtm_kv_tools import cases


def encode(s):
    return list(map(ord, s))


class InputChecks(unittest.TestCase):
    def test_shapes(self):
        items = inputs(encode)
        self.assertEqual(len(items), 42)
        self.assertEqual(sum(r.old != r.new for r in items[:32]), 16)
        self.assertTrue(all(len(r.new) > len(r.old) for r in items[32:34]))
        for r in items[34:]:
            x = r.relative(np.asarray(r.options()))
            self.assertLess(x[:, 3].sum(), x[:, 2].sum())
            self.assertGreater(x[:, 3].sum(), 0)
            self.assertEqual(r.new[r.edit + 1 :], r.old[r.edit + 1 :])

    def test_isolation(self):
        c = cases(0)[0]
        row = prepare(visible(c), encode, 0, 0)
        c["error"] = 3
        c["target"] = [6, 7]
        self.assertEqual(prepare(visible(c), encode, 0, 0), row)
        self.assertEqual(digit_tokens(encode), [48, 49])
        with self.assertRaises(ValueError):
            digit_tokens(lambda x: [0])
        for flag in (False, True):
            items = inputs(encode)
            t, p, v, m = layout(items, flag)
            for i, r in enumerate(items):
                last, a, b = r.ends(flag)
                self.assertEqual(int(v[i].sum()), b + 1)
                self.assertEqual(p[i, a], p[i, b])
                self.assertTrue(m[i, b, :a].all() and m[i, a, a] and m[i, b, b])
                self.assertFalse(m[i, b, a] or m[i, a, b] or m[i, last, a])
                self.assertEqual(t[i, a : b + 1].tolist(), [48, 49])
