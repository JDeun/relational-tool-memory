import unittest

import numpy as np
import rtm_repair_memobind_data as d


class LayoutTest(unittest.TestCase):
    def test_names(self):
        x = d.sources()
        self.assertEqual(len(set(x["aliases"].flat)), 64)
        self.assertEqual(d.ROWS.shape, (1024, 6))
        np.testing.assert_array_equal(np.bincount(x["order"]), [16, 16])
        np.testing.assert_array_equal(np.bincount(x["styles"]), [2] * 16)
        for i, lang in np.ndindex(32, 2):
            a, b = x["aliases"][i]
            s, t = x["instructions"][i, lang]
            self.assertEqual(
                s.replace('"' + a + '"', '"_"')
                .replace('"' + b + '"', '"' + a + '"')
                .replace('"_"', '"' + b + '"'),
                t,
            )
            self.assertEqual(
                sorted("".join(x["headers"][i, lang, 0])),
                sorted("".join(x["headers"][i, lang, 1])),
            )
            self.assertIn(a, x["headers"][i, lang, 0, x["order"][i]])
            self.assertIn(b, x["headers"][i, lang, 1, x["order"][i]])
