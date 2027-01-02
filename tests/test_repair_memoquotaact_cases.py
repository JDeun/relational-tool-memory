"""R8041. Verify the two regional guards and independently derived optimal calls."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memoquotaact_cases as cases


class TestQuotaCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = cases.build()

    def test_real_policy_boundaries(self):
        for transport, site, preferred, mode in product(
            ("openapi", "mcp"), ("north", "south"), ("amber", "slate"), range(4)
        ):
            args = transport, site, preferred, mode
            with self.subTest(args=args):
                other = "slate" if preferred == "amber" else "amber"
                limited, free = (preferred, other) if mode else (other, preferred)
                last = (4, 4, 6, 7)[mode]
                self.assertIs(cases.accepts(*args, limited, last), True)
                self.assertIs(cases.accepts(*args, limited, last + 1), False)
                self.assertIs(cases.accepts(*args, free, 99), True)

    def test_product_and_visible_evidence(self):
        d = self.d
        columns = ("site", "transport", "preferred", "reliability", "old", "mode")
        expected = product(
            ("north", "south"),
            ("openapi", "mcp"),
            ("amber", "slate"),
            (0, 1),
            (0, 1),
            range(4),
        )
        self.assertEqual(
            list(zip(*(d[k] for k in columns), strict=True)), list(expected)
        )
        self.assertEqual(d["allowed"].shape, (128, 2, 8))
        self.assertEqual(d["target"].shape, (128, 2))
        self.assertEqual(d["target"].dtype.kind, "i")
        for k in ("past", "current", "probe", "allowed"):
            self.assertEqual(d[k].dtype.kind, "b")
        np.testing.assert_array_equal(d["past"], d["old"] == 1)
        np.testing.assert_array_equal(d["current"], d["mode"] != 0)
        np.testing.assert_array_equal(d["probe"], d["mode"] != 1)
        # The modes with caps six and seven have indistinguishable receipts.
        for key in ("past", "current", "probe"):
            np.testing.assert_array_equal(d[key][2::4], d[key][3::4])

    def test_permissions_and_optimal_actions(self):
        d = self.d
        for i in range(128):
            pref = int(d["preferred"][i] == "slate")
            self.assertEqual(d["other"][i], ("slate", "amber")[pref])
            mode = d["mode"][i]
            maximum = (8, 4, 6, 7)[mode]
            np.testing.assert_array_equal(
                d["allowed"][i, pref], np.arange(1, 9) <= maximum
            )
            np.testing.assert_array_equal(
                d["allowed"][i, 1 - pref], np.arange(1, 9) <= (8 if mode else 4)
            )
            expected = (1 - pref, 8) if mode == 1 else (pref, maximum)
            self.assertEqual(tuple(d["target"][i]), expected)
        tied = np.ones((2, 8), bool)
        tied[0, 5:] = False
        with self.assertRaises(ValueError):
            cases._best(tied, "amber")

    def test_invalid_inputs(self):
        args = ["openapi", "north", "amber", 0, "slate", 6]
        for index, invalid in (
            (0, "other"),
            (1, "west"),
            (2, "grey"),
            (3, -1),
            (3, 4),
            (3, True),
            (4, "unknown"),
            (5, 1.5),
            (5, -1),
        ):
            with (
                self.subTest(index=index, invalid=invalid),
                self.assertRaises(
                    TypeError if type(invalid) in (bool, float) else ValueError
                ),
            ):
                cases.accepts(*args[:index], invalid, *args[index + 1 :])


if __name__ == "__main__":
    unittest.main()
