import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mirach as m


def posterior(row):
    return Q(row[0], sum(row))


class MirachTests(unittest.TestCase):
    def test_one_match(self):
        data = m.laws(1)
        self.assertEqual(posterior(data["P"]["now"][1]), Q(49, 86))
        self.assertEqual(posterior(data["R"]["now"][1]), Q(46, 86))

    def test_one_mismatch(self):
        data = m.laws(1)
        self.assertEqual(posterior(data["P"]["now"][0]), Q(1, 14))
        self.assertEqual(posterior(data["R"]["now"][0]), Q(4, 14))

    def test_single_observation_cannot_predict_next(self):
        for world in m.laws(1).values():
            for row in world["next"]:
                self.assertEqual(posterior(row), Q(1, 2))

    def test_two_step_signal(self):
        data = m.laws(2)
        for word in (2, 3):
            self.assertEqual(posterior(data["R"]["next"][word]), Q(715, 1376))
            self.assertEqual(posterior(data["P"]["next"][word]), Q(1403, 2752))

    def test_lag_two_covariance(self):
        rows = m.laws(3)["R"]["now"]
        self.assertEqual(
            Q(sum(rows[5]) + sum(rows[7]), sum(map(sum, rows))) - Q(43, 50) ** 2,
            Q(81, 40000),
        )

    def test_short_path_agreement(self):
        self.assertEqual(m.laws(3), m.path_laws(3))

    def test_no_empty_or_long_records(self):
        for n in (0, 9):
            with self.assertRaises(ValueError):
                m.laws(n)
