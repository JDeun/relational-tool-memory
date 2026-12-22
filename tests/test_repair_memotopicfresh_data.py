import unittest

import numpy as np
import rtm_repair_memotopicfresh_data as p
from rtm_repair_memotopic_verify import _worlds


class TestFresh(unittest.TestCase):
    def test_split(self):
        _, d = p.report()
        previous = p.io.load(p.first.DEST, p.PINS[8086])
        _worlds(d)
        view = p.public(d)
        for key in view:
            np.testing.assert_array_equal(view[key][:256], previous[key][:256])
        self.assertEqual(
            set(view), {"keys", "cards", "query", "site", "preferred", "transport"}
        )
        self.assertFalse(set(view["query"][256:]) & set(previous["query"]))
        self.assertEqual(d["match"][d["rows"][::4]].sum(), 16)
        np.testing.assert_array_equal(view["keys"][256:, 1:3], 1)
        d["rows"][0] = d["rows"][1]
        with self.assertRaises(ValueError):
            p.public(d)
