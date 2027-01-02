import unittest
from collections import Counter
from itertools import combinations

import rtm_repair_memodayproofbudget_supplement as supp


class AuditDistributionTest(unittest.TestCase):
    def test_subset_multiplicity_and_negative_hits(self):
        values = [2, -2, 1, 1, 0, 0, 0, -1, 3]
        for take in range(10):
            direct = Counter(sum(group) for group in combinations(values, take))
            self.assertEqual(supp.distribution(values, take), direct)
        with self.assertRaises(ValueError):
            supp.distribution(values, 10)
