"""Three single-condition examples only. Do not open the REEF grid."""

import json
import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_reef as reef


class Reef(unittest.TestCase):
    def test_uninformative_history_informative_recheck(self):
        # Opposite effects, strong wiring, no convention evidence.
        mass, results = reef.case((3, 0, 3, 3), "50", (0, 1))
        self.assertEqual(mass, F(37, 200) ** 2 * F(13, 50) * F(1, 8) * F(1, 3))
        actual = results["adaptive"]
        self.assertEqual(actual, results["ignore"])
        self.assertEqual(actual["skipAccuracy"], F(1, 2))
        self.assertEqual(actual["exclusiveC"], 1)
        self.assertEqual(actual["C"], 1)
        self.assertGreater(actual["accuracy"], actual["skipAccuracy"])
        self.assertTrue(all(type(x) is F for r in results.values() for x in r.values()))
        totals = reef._empty()
        reef._add(totals, results, F(1))
        report = reef.summarize(totals, 1)
        self.assertFalse(report["strictVsAll"])
        self.assertFalse(report["strictVs"]["ignore"])
        parsed = json.loads(json.dumps(report, default=str, allow_nan=False))
        self.assertEqual(parsed["policies"]["adaptive"]["actions"]["C"], "1")

    def test_inverted_channel(self):
        # All three observed positives favor bit zero under a mostly
        # inverted channel. Score even a wrong prior under the real law.
        _, results = reef.case((3, 0, 3, 3), "80", (0, 1))
        self.assertEqual(reef.history(3, F(4, 5))[1], F(1, 65))
        self.assertGreater(
            results["reverse"]["skipAccuracy"], results["trust"]["skipAccuracy"]
        )
        self.assertGreater(
            results["adaptive"]["accuracy"], results["trust"]["accuracy"]
        )
        self.assertLess(
            results["adaptive"]["skipBrier"], results["reverse"]["skipBrier"]
        )

    def test_explicit_role_independent_of_convention(self):
        _, results = reef.case((3, 0, 1, 1), "10", (1, 1))
        for row in results.values():
            self.assertEqual(row, results["adaptive"])
            self.assertEqual(row["C"], 0)
            self.assertEqual(row["cBeatsSkip"], 0)
            self.assertEqual(row["alwaysCAccuracy"], row["skipAccuracy"])
            self.assertEqual(row["alwaysCBrier"], row["skipBrier"])
