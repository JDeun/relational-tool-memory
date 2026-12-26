import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sambar as s


class SambarTest(unittest.TestCase):
    def test_sign_marginal_and_copy_direction(self):
        row = s.latent("strong", "111")
        self.assertEqual(row[1, 1, 1, 1], Q(295, 512))
        self.assertEqual(row[-1, -1, -1, -1], Q(217, 512))
        fresh = s.latent("strong", "000")
        expected = s.prefixes(fresh, 2)[1, -1]
        self.assertEqual(s.latent("strong", "011")[1, -1, 1, 1], expected)
        self.assertEqual(s.latent("strong", "011", True)[1, -1, -1, -1], expected)
        self.assertEqual(s.latent("weak", "000"), s.latent("weak", "111", True))

    def test_unconditional_continue_cost(self):
        w, t = dict.fromkeys(s.OBS, Q(0)), dict.fromkeys(s.OBS, Q(0))
        w[-1, 1, 1, 1] = Q(1)
        t[1, 1, 1, 1] = Q(1)
        self.assertEqual(s.upper(w, t, Q(0), 0), s.FALLBACK)
        for d in (1, 2):
            self.assertEqual(s.upper(w, t, Q(1, 64), d), Q(53, 64) - Q(1, 64))
            self.assertEqual(s.upper(w, t, Q(1, 4), d), s.FALLBACK)

    def test_mixed_early_stop(self):
        policy = s.decisions([("1/3", 1), ("2/3", [0, [0, [0, [1, 0]]]])])
        row = s.replay(
            "strong", {(-1, 1, 1, 1): Q(1, 2), (1, 1, 1, -1): Q(1, 2)}, policy, Q(1, 64)
        )
        self.assertEqual(row["trust"], Q(2, 3))
        self.assertEqual(row["reads"], Q(5, 3))
        self.assertEqual(row["fourth"], Q(1, 3))
        self.assertEqual(row["net"], Q(3, 4) + Q(2, 3) * Q(5, 32) - Q(5, 192))

    def test_uniform_masks(self):
        masks = {m: dict.fromkeys(s.OBS, Q(int(m, 2))) for m in s.MASKS}
        values = [row[s.OBS[0]] for row in s.k_tables(masks)]
        self.assertEqual(values, [0, Q(7, 3), Q(14, 3), 7])

    def test_bad_policy(self):
        for mix in (
            [],
            [(0, 0)],
            [(1, True)],
            [(1, [1])],
            [(1, [0, [0, [0, [0, [0, 0]]]]])],
        ):
            with self.assertRaises(ValueError):
                s.decisions(mix)
