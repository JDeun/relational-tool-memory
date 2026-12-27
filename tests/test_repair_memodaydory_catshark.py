import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_catshark as c


class CatsharkTest(unittest.TestCase):
    def test_scalar_posterior_on_first_coordinate(self):
        state = c.encode(c.FACTORS["identity"])
        x = (3, 0, 0)
        update = c.rule(state, x, 8, 4)
        self.assertEqual(update, c.Rule((1, 0, 0), F(1, 5), (0, 0, 0, 6)))
        changed = c.apply(state, update)
        self.assertEqual(changed[0], (F(4, 5), 0, 0, 2))
        self.assertEqual(
            c.decode(changed),
            (
                (F(8, 5), -2, 3),
                ((F(16, 25), 0, 0), (0, 1, 0), (0, 0, 1)),
            ),
        )
        back = c.rule(changed, x, 8, 4, remove=True)
        self.assertEqual(back.beta, F(-1, 4))
        self.assertEqual(c.apply(changed, back), state)
        self.assertNotEqual(c.apply(changed, back._replace(beta=0)), state)
        feedback = c.feedback(changed, back)
        self.assertNotEqual(feedback.value[0], 0)
        self.assertEqual(c.apply(changed, feedback), state)

    def test_orientation_of_nonsymmetric_factor(self):
        lower = ((2, 0, 0), (1, -2, 0), (-1, 2, 3))
        self.assertEqual(
            c.decode(c.encode(lower)),
            (
                (2, 5, 4),
                ((4, 2, -2), (2, 5, -5), (-2, -5, 14)),
            ),
        )
        key = (F(-3, 5), 0, F(4, 5))
        c.check(lower, key, (8, 15, 17), -5)

    def test_zero_input_and_nullspace(self):
        state = c.encode(((1, 0, 0), (0, 1, 0), (0, 0, 0)))
        for x in ((0, 0, 0), (0, 0, 3)):
            for remove in (False, True):
                u = c.rule(state, x, 7, 2, remove=remove)
                self.assertIsNone(u)
                self.assertEqual(c.apply(state, u), state)
                self.assertEqual(
                    c.gaussian(*c.decode(state), x, 7, 2, remove=remove),
                    c.decode(state),
                )

    def test_invalid_downdate_and_nonrational_root(self):
        state = c.encode(c.FACTORS["identity"])
        with self.assertRaises(ValueError):
            c.rule(state, (0, 0, 0), 0, 0)
        with self.assertRaises(ValueError):
            c.rule(state, (1, 0, 0), 1, 1, remove=True)
        with self.assertRaises(ValueError):
            c.gaussian(*c.decode(state), (0, 2, 0), 1, 1, remove=True)
        with self.assertRaisesRegex(ValueError, "irrational"):
            c.root(F(2, 3))

    def test_rational_path_to_zero(self):
        first, last = c.small(3), c.small(31)
        self.assertGreater(F(first["length"]), F(last["length"]))
        self.assertLess(first["value"], last["value"])
        self.assertGreater(F(first["beta_times_value"]), F(last["beta_times_value"]))


if __name__ == "__main__":
    unittest.main()
