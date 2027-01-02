import unittest

import rtm_repair_memodaydory_fisher as f


def row(index, n=1, value=2):
    return f.Row(
        f.SEEDS[0],
        n,
        index,
        {"fixed": 4, "adaptive": value, "down": value, "halfmap": value},
    )


class FisherTest(unittest.TestCase):
    def test_first_change_boundary(self):
        self.assertEqual(f.required(3, 4), 16)
        self.assertEqual(f.required(4, 4), 4)
        self.assertEqual(f.required(16, 16), 16)
        self.assertEqual(f.required(16, 0), 0)
        for args in ((-1, 2), (17, 4), (0, 3), (True, 1)):
            with self.assertRaises(ValueError):
                f.required(*args)

    def test_storage_reuse(self):
        total = f.totals([row(1), row(1, 3), row(2)])
        self.assertEqual(total["rows"], 3)
        self.assertEqual(total["unique_prefixes"], 2)
        self.assertEqual(
            total["bytes"],
            {"fixed": 976, "adaptive": 1040, "down": 980, "halfmap": 548},
        )
        self.assertEqual(total["generated"]["adaptive"], 6)

    def test_drop_entire_tool(self):
        result = f.summary([row(0), row(31), row(32, value=4)])
        self.assertEqual(result["drop_tool"][0]["rows"], 1)
        self.assertFalse(result["strict_after_drop"]["adaptive"])
        self.assertEqual(result["minimum_drop_gain"]["down"], 0)

    def test_matched_intersection(self):
        result = f.paired([row(1), row(2)], [row(2, value=1), row(3)])
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["direct_only"], 1)
        self.assertEqual(result["matrix_minus_direct"]["adaptive"], 1)

    def test_audit_includes_held_rows(self):
        case = {
            "seed": f.SEEDS[0],
            "flipped": 1,
            "first": [16] * 255 + [0],
            "changed": [True] + [False] * 222 + [True] * 33,
            "methods": {
                name: {
                    "cuts": [4] * 256,
                    "bytes": size,
                    "generated": 255 * 4 + 16,
                    "state_errors": 0,
                    "token_errors": 0,
                }
                for name, size in f.BYTES.items()
            },
        }
        rows, checks = f.audit(case)
        self.assertEqual([r.index for r in rows], [0, 223])
        self.assertEqual(checks["fixed"]["generated"], 1036)
        case["methods"]["down"]["generated"] -= 16
        with self.assertRaises(ArithmeticError):
            f.audit(case)
