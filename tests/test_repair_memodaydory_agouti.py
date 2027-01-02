import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_agouti as a


class AgoutiTest(unittest.TestCase):
    def test_partition_relabelling(self):
        self.assertEqual(len(a.PARTS), 15)
        self.assertEqual((a.PARTS[0], a.PARTS[-1]), ("0000", "0123"))
        self.assertNotIn("0211", a.PARTS)

    def test_repeated_source_and_hidden_sign(self):
        p = a.latent("strong", "0101", 1)
        n = a.latent("strong", "0101", -1)
        self.assertEqual(p[1, -1, 1, -1], Q(63, 256))
        self.assertEqual(p[1, -1, -1, -1], 0)
        self.assertEqual(n[1, 1, 1, 1], Q(49, 256))
        self.assertEqual(
            a.average([n, p], (Q(1, 16), Q(15, 16))), a.latent("strong", "0101")
        )

    def test_independent_next_event(self):
        policy = a.decisions([("1/4", 0), ("3/4", 1)])
        table = {(1, -1, -1, 1): Q(1)}
        row = a.replay(table, policy, "weak", Q(1, 4096))
        self.assertEqual(row["fixes"], Q(27, 256))
        self.assertEqual(row["losses"], Q(63, 256))
        self.assertEqual(row["cost"], 0)

    def test_force_ignores_unused_branches(self):
        mix = [("1/2", 1), ("1/2", [0, [1, 0]])]
        obs = (-1, 1, 1, 1)
        self.assertEqual(a.decisions(mix)[obs], (Q(1, 2), Q(1, 2), 0))
        forced = a.decisions(mix, force=True)
        self.assertEqual(forced[obs], (Q(1, 2), 4, 1))
        row = a.replay({obs: Q(1)}, forced, "strong", Q(1, 256))
        self.assertEqual(row["cost"], Q(1, 64))
        self.assertEqual(row["score"], 100 * row["net"])

    def test_upper(self):
        w, s = dict.fromkeys(a.OBS, Q(0)), dict.fromkeys(a.OBS, Q(0))
        w[-1, 1, 1, 1], s[1, 1, 1, 1] = Q(1), Q(1)
        self.assertEqual(a.upper(w, s, 0, Q(0)), a.BASE)
        self.assertEqual(a.upper(w, s, 2, Q(1, 32)), Q(27, 32) - Q(1, 32))
        self.assertEqual(a.upper(w, s, 3, Q(1, 4)), a.BASE)

    def test_stress_adversary_conditions(self):
        def rows(target, minimum):
            return {k: {"net": minimum if k == target else Q(1)} for k in a.PARTS}

        checks = a.stress(
            rows("0000", Q(0)),
            rows("0123", Q(1, 2)),
            {-1: rows("0101", Q(0)), 1: rows("0011", Q(1, 2))},
        )
        self.assertEqual(checks["weak_copies"]["worst"], Q(1, 4))
        self.assertEqual(checks["depends_on_e"]["worst_keys"], [("0101", "0011")])
        self.assertEqual(checks["depends_on_e"]["worst"], Q(47, 64))

    def test_limits(self):
        for mix in (
            [(0, 0)],
            [(1, True)],
            [(1, [1])],
            [(1, [0, [0, [0, [0, [0, 1]]]]])],
        ):
            with self.assertRaises(ValueError):
                a.decisions(mix)
