"""Hand checks of the reference-tool transition and law partitions."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_barometer import (
    World,
    classes,
    iid_witness,
    joint_law,
    summarize,
)


class BarometerTests(unittest.TestCase):
    def test_same_polarity_independent_errors(self):
        world = World(F(1, 4), F(1, 4), 0, 0)
        self.assertEqual(joint_law(world, 1), (F(5, 8), F(3, 8)))
        self.assertEqual(joint_law(world, 2), tuple(F(n, 16) for n in (7, 3, 3, 3)))

    def test_frozen_sensor_and_polarity(self):
        law = joint_law(World(F(1, 8), F(3, 4), 0, 1), 3)
        self.assertEqual(law, (F(5, 16), 0, 0, 0, 0, 0, 0, F(11, 16)))

    def test_third_error_copies_the_second(self):
        # With zero polarity, 011 has probability (3/4)(1/8)(5/8).
        law = joint_law(World(F(1, 4), 0, F(1, 2), F(1, 2)), 3)
        self.assertEqual(law[0b011], F(15, 256))
        self.assertEqual(law[0b101], F(3, 256))

    def test_independent_updates_can_cancel(self):
        # Both hidden bits individually change with probability 3/16.
        law = joint_law(World(F(1, 4), F(1, 4), F(1, 2), F(1, 2)), 2)
        self.assertEqual(law[1] + law[2], F(2 * 3 * 13, 256))

    def test_nuisance_collisions_are_not_target_collisions(self):
        x = World(F(1, 8), F(1, 2), 0, 0)
        y = x._replace(c=1)
        z = x._replace(a=F(3, 8))
        summary = summarize(classes({w: joint_law(w, 1) for w in (x, y)}))
        self.assertEqual(summary["ah_conflict_classes"], 0)
        summary = summarize(classes({w: joint_law(w, 1) for w in (x, y, z)}))
        self.assertEqual(summary["ah_conflict_classes"], 1)
        self.assertEqual(summary["h_conflict_classes"], 0)

    def test_iid_witness_requires_refresh(self):
        x = World(F(1, 4), F(1, 4), 1, 0)
        y = World(F(3, 8), 0, 1, 0)
        groups = classes({w: joint_law(w, 2) for w in (x, y)})
        self.assertEqual(summarize(groups)["h_conflict_world_pairs"], 1)
        witness = iid_witness(groups)
        self.assertEqual(witness["iid_p_one"], F(3, 8))
        self.assertEqual(
            witness["joint_law_depth_2"], tuple(F(n, 64) for n in (25, 15, 15, 9))
        )
        # The same marginal with perfect persistence also aliases these two
        # worlds, but the product-of-Bernoulli-probabilities proof cannot apply.
        frozen = [w._replace(r=0, c=1) for w in (x, y)]
        with self.assertRaises(ValueError):
            iid_witness(classes({w: joint_law(w, 2) for w in frozen}))


if __name__ == "__main__":
    unittest.main()
