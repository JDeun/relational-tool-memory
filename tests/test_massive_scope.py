"""Isolated small cases, without external data or the full experiment."""

import unittest
from unittest.mock import patch

import massive_scope as scope


class ScopeTest(unittest.TestCase):
    @patch("massive_service.SEED", 472401001)
    def test_distinguishable(self):
        result = scope.run_scope(4)
        self.assertEqual(
            result["adaptive"]["direct"],
            {"correct": 192, "total": 192, "queries": 64, "missed_skips": 0},
        )
        self.assertEqual(result["hidden"]["total"], 128)
        self.assertEqual(result["hidden"]["ambiguous"], 16)
        self.assertEqual(result["hidden"]["upper"], 120)
        self.assertEqual(result["hidden"]["scores"]["direct"]["correct"], 120)
        self.assertEqual(result["hidden"]["scores"]["abstain"]["withheld"], 16)

    def test_missing_address(self):
        for i in range(3):
            for left, right in (("workspace", "union"), ("function", "cell")):
                self.assertEqual(
                    scope.mask(3, i, left) ^ scope.mask(3, i, right), 1 << (3 + i)
                )
                a, b = (scope.scenario(3, i, c) for c in (left, right))
                self.assertEqual(a.probe(i), b.probe(i))
                self.assertNotEqual(a.execute(1, i, 1), b.execute(1, i, 1))


if __name__ == "__main__":
    unittest.main()
